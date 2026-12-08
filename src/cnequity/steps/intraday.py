"""Intraday steps: minute_bars.

Kept out of the ``steps.bars`` package because it shares almost nothing with the daily
path — different horizon, different scope, different schedule — and because a
reader looking for what runs on the daily waves should not have to skip past a
step that never does.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import polars as pl

from cnequity.domain.canonical import dedupe_by_primary_key
from cnequity.sources.qmt_bridge import fetch_minute_bars_qmt
from cnequity.config import Config
from cnequity.datasets.minute_bars.source import fetch_minute_bars, pages_for_window
from cnequity.domain.datasets import get_dataset, intraday_datasets
from cnequity.domain.schemas import normalize_with_source
from cnequity.orchestrator.outcomes import SourcePayloadError, SourceUnavailableError
from cnequity.orchestrator.registry import register_step
from cnequity.query.calendar import list_trading_dates
from cnequity.query.intraday_scope import MinuteBarsScopeError as MinuteBarsScopeError
from cnequity.run_scope import backfill_of
from cnequity.sources.tdx_protocol.client import reset_tdx_server_cache
from cnequity.steps.common import incremental_window, instrument_metadata, load_symbols
from cnequity.storage import StagingWriter

logger = logging.getLogger(__name__)

# Symbols per staged batch. Small enough that a killed backfill loses minutes
# rather than hours, large enough that the parquet footers stay negligible.
#
# Also the reconnect unit: `fetch_minute_bars` opens fresh TDX connections per
# call, so this many symbols is also how often a full-market sweep pays for a
# TCP handshake. At 50, a 7,747-symbol seed reconnects ~155 times; one of
# those handshakes timed out under sustained load (measured) and — before the
# per-batch try/except below existed — took the whole step down with it. 200
# keeps the same order-of-magnitude "loses minutes, not hours" property while
# cutting reconnects roughly 4x.
_BATCH_SYMBOLS = 200


def _validate_minute_batch(
    df: pl.DataFrame,
    symbols: list[str],
    start: date,
    end: date,
    frequency: str,
) -> pl.DataFrame:
    """Reject a vendor frame that escapes its symbol/date/frequency scope."""
    required = ("symbol", "trade_date", "frequency")
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise SourcePayloadError(f"{frequency}: minute response is missing {missing}")
    normalized = df.with_columns(
        pl.col("symbol").cast(pl.Utf8, strict=False),
        pl.col("trade_date").cast(pl.Date, strict=False),
        pl.col("frequency").cast(pl.Utf8, strict=False),
    )
    returned_symbols = normalized.get_column("symbol")
    if returned_symbols.null_count():
        raise SourcePayloadError(f"{frequency}: minute response returned a null symbol")
    unexpected = sorted(set(returned_symbols.to_list()) - set(symbols))
    if unexpected:
        raise SourcePayloadError(
            f"{frequency}: minute response returned unexpected symbol(s): "
            + ", ".join(unexpected[:5])
        )
    dates = normalized.get_column("trade_date")
    invalid_dates = (
        dates.is_null() | (dates < start).fill_null(False) | (dates > end).fill_null(False)
    )
    if normalized.filter(invalid_dates).height:
        raise SourcePayloadError(
            f"{frequency}: minute response returned row(s) outside "
            f"requested window {start.isoformat()}..{end.isoformat()}"
        )
    returned_frequencies = set(normalized.get_column("frequency").drop_nulls().to_list())
    if returned_frequencies != {frequency}:
        raise SourcePayloadError(
            f"{frequency}: minute response returned unexpected frequency values "
            f"{sorted(returned_frequencies)}"
        )
    return normalized


def _fetch_minute_bars_with_priority(
    symbols: list[str],
    start: date,
    end: date,
    *,
    dataset: str,
    frequency: str,
    rate_limit,
    backfill: bool,
    config: Config,
    max_pages: int | None,
    workers: int,
    expected_dates: list[date] | None = None,
) -> tuple[pl.DataFrame, list[str], str]:
    """Prefer QMT; TDX fills the holes the local bridge leaves.

    Two hole shapes, both real (2026-11-04 全窗 5m 回补):

    - whole symbols QMT never answers — the original fallback;
    - **date holes**: QMT answers a symbol but only with its recent window
      (the bridge's minute retention is shallow), so the symbol counted as
      "covered" and its older dates stayed empty even though TDX serves them
      — 14 of 35 rebalance dates went unfilled that way. ``expected_dates``
      (the lake calendar) makes the coverage check per (symbol, trade_date);
      without it the function keeps the cheap old behavior rather than
      guessing which dates should exist.

    TDX pages back from the live tip regardless of window width, so one wide
    span over all hole dates costs the same request budget as narrow spans.
    """
    if not getattr(config, "qmt_bridge_enabled", False):
        df, failed = fetch_minute_bars(
            symbols,
            start,
            end,
            frequency=frequency,
            rate_limit=rate_limit,
            backfill=backfill,
            config=config,
            max_pages=max_pages,
            require_complete=True,
            workers=workers,
        )
        return normalize_with_source(df, "tdx_protocol", dataset=dataset), failed, "tdx_protocol"

    try:
        qmt_df = fetch_minute_bars_qmt(
            symbols,
            start,
            end,
            frequency=frequency,
            config=config,
        )
    except Exception as exc:
        logger.warning("QMT %s bars failed; falling back to TDX: %s", frequency, exc)
        qmt_df = pl.DataFrame()

    if qmt_df.is_empty():
        df, failed = fetch_minute_bars(
            symbols,
            start,
            end,
            frequency=frequency,
            rate_limit=rate_limit,
            backfill=backfill,
            config=config,
            max_pages=max_pages,
            require_complete=True,
            workers=workers,
        )
        return normalize_with_source(df, "tdx_protocol", dataset=dataset), failed, "tdx_protocol"

    observed = set(qmt_df["symbol"].unique().to_list())
    missing = [symbol for symbol in symbols if symbol not in observed]

    combined = qmt_df
    tdx_used = False

    if expected_dates and symbols != missing:
        # 日期级缺口：只问 QMT 部分覆盖的码，只补它缺的日期跨度。
        expected_set = set(expected_dates)
        covered_by_symbol: dict[str, set[date]] = {}
        for symbol, trade_day in zip(
            qmt_df.get_column("symbol").to_list(),
            qmt_df.get_column("trade_date").to_list(),
            strict=False,
        ):
            covered_by_symbol.setdefault(symbol, set()).add(trade_day)
        hole_symbols: set[str] = set()
        hole_dates: set[date] = set()
        for symbol in symbols:
            if symbol not in observed:
                continue  # 整码缺失走下面的整窗路径
            holes = expected_set - covered_by_symbol.get(symbol, set())
            if holes:
                hole_symbols.add(symbol)
                hole_dates |= holes
        if hole_symbols:
            hole_lo, hole_hi = min(hole_dates), max(hole_dates)
            logger.info(
                "%s: %d symbol(s) have %s date holes in %s..%s; TDX date fill",
                dataset,
                len(hole_symbols),
                frequency,
                hole_lo,
                hole_hi,
            )
            try:
                hole_df, _hole_failed = fetch_minute_bars(
                    sorted(hole_symbols),
                    hole_lo,
                    hole_hi,
                    frequency=frequency,
                    rate_limit=rate_limit,
                    backfill=backfill,
                    config=config,
                    max_pages=max_pages,
                    require_complete=True,
                    workers=workers,
                )
            except Exception as exc:
                # 洞式回填失败不把部分覆盖的码标成 failed——它们已有 QMT
                # 行；剩余缺口由水位/覆盖报告如实呈现。
                logger.warning(
                    "TDX %s date-hole fill failed (%s..%s): %s",
                    frequency,
                    hole_lo,
                    hole_hi,
                    exc,
                )
            else:
                if not hole_df.is_empty():
                    combined = pl.concat(
                        [
                            combined,
                            normalize_with_source(
                                hole_df, "tdx_protocol", dataset=dataset
                            ),
                        ],
                        how="diagonal_relaxed",
                    )
                    combined = dedupe_by_primary_key(combined, dataset)
                    tdx_used = True

    if not missing:
        return combined, [], "mixed" if tdx_used else "qmt_bridge"

    try:
        fallback_df, failed = fetch_minute_bars(
            missing,
            start,
            end,
            frequency=frequency,
            rate_limit=rate_limit,
            backfill=backfill,
            config=config,
            max_pages=max_pages,
            require_complete=True,
            workers=workers,
        )
    except Exception as exc:
        logger.warning("TDX %s bars gap fill failed: %s", frequency, exc)
        return combined, missing, "mixed" if tdx_used else "qmt_bridge"

    fallback_df = normalize_with_source(
        fallback_df, "tdx_protocol", dataset=dataset
    )
    combined = pl.concat([combined, fallback_df], how="diagonal_relaxed")
    combined = dedupe_by_primary_key(combined, dataset)
    failed = sorted(set(failed) | (set(missing) - set(combined["symbol"].unique().to_list())))
    return combined, failed, "mixed"


def _filter_all_scope_to_listed_symbols(
    config: Config, symbols: list[str], start: date, end: date
) -> list[str]:
    """Drop delisted/future listings from a current intraday sweep.

    ``load_symbols`` is intentionally survivorship-free and therefore includes
    historical instruments. That is correct for daily history, but an ``all``
    intraday window against the current TDX tip would otherwise spend a full
    request batch on every old code and report a misleading all-empty result.
    Keep symbols absent from metadata (forward-compatible with partial lakes),
    while excluding known names whose listing span cannot overlap the window.
    """
    try:
        metadata = instrument_metadata(config)
    except (AttributeError, OSError, RuntimeError):
        return symbols
    required = {"symbol", "list_date", "delist_date"}
    if metadata.is_empty() or not required.issubset(metadata.columns):
        return symbols

    metadata = metadata.with_columns(
        pl.col("symbol").cast(pl.Utf8, strict=False),
        pl.col("list_date").cast(pl.Date, strict=False),
        pl.col("delist_date").cast(pl.Date, strict=False),
    )
    known = set(metadata.get_column("symbol").drop_nulls().to_list())
    active = set(
        metadata.filter(
            (pl.col("list_date").is_null() | (pl.col("list_date") <= end))
            & (pl.col("delist_date").is_null() | (pl.col("delist_date") >= start))
        )
        .get_column("symbol")
        .drop_nulls()
        .to_list()
    )
    filtered = [symbol for symbol in symbols if symbol not in known or symbol in active]
    excluded = len(symbols) - len(filtered)
    if excluded:
        logger.info(
            "minute_bars scope=all: excluded %d symbol(s) outside %s..%s listing span",
            excluded,
            start,
            end,
        )
    return filtered


def horizon_start(dataset: str, today: date) -> date | None:
    """Earliest date the source still serves, or None when unbounded."""
    return get_dataset(dataset).earliest_available(today)


def _window(config: Config, dataset: str, trade_date: date) -> tuple[date, date]:
    """Fetch window, clamped to the source's retention horizon.

    Clamping rather than failing: a first run legitimately asks for more than
    the source has, and the honest answer is "here is everything that exists",
    with the clamp logged so it is not mistaken for complete history.
    """
    if backfill_of(config).active:
        end = backfill_of(config).end or trade_date
        start = backfill_of(config).start or (end - timedelta(days=365))
    else:
        start = incremental_window(config, dataset, trade_date)
        end = trade_date

    earliest = horizon_start(dataset, trade_date)
    if earliest is not None and start < earliest:
        logger.warning(
            "%s: requested start %s is older than the source horizon "
            "(~%s, %d trading days); clamping to %s",
            dataset,
            start,
            earliest,
            get_dataset(dataset).history_horizon_days,
            earliest,
        )
        start = earliest
    return start, min(end, trade_date)


def capture_intraday_bars(
    config: Config,
    trade_date: date,
    run_id: str,
    *,
    dataset: str,
    frequency: str,
) -> dict:
    """Capture *frequency* bars for the configured scope into *dataset*.

    Never on the default daily waves. Full-market 1m is ~35MB a day and would
    change what `cne init` costs a user who never asked for it, so this runs
    only when a config opts in, only over the scope that config names, and only
    for the frequencies it lists.
    """
    if not config.minute_bars_enabled:
        return {
            "rows_read": 0,
            "rows_written": 0,
            "note": "intraday capture disabled ([minute_bars].enabled = false)",
        }
    if frequency not in config.minute_bars_frequencies:
        return {
            "rows_read": 0,
            "rows_written": 0,
            "note": (
                f"{frequency} not in [minute_bars].frequencies "
                f"({', '.join(config.minute_bars_frequencies) or 'empty'})"
            ),
        }

    start, end = _window(config, dataset, trade_date)
    if start > end:
        return {"rows_read": 0, "rows_written": 0, "note": f"empty window {start}..{end}"}
    symbols = resolve_scope(config)
    if (config.minute_bars_scope or "").strip() == "all":
        symbols = _filter_all_scope_to_listed_symbols(config, symbols, start, end)
    if not symbols:
        return {
            "rows_read": 0,
            "rows_written": 0,
            "symbols": 0,
            "note": f"no listed symbols in {start}..{end}",
        }

    # Bound the page walk: without it, every symbol is paged back to its full
    # retention depth and the extra pages are then discarded by the window
    # filter — 29 requests where 1 would do on the daily path.
    #
    # The depth is trade_date -> start, NOT end -> start. The wire always pages
    # back from the live tip (offset 0 = today), regardless of what `end` is,
    # so a backfill slice near the historical edge still has to walk through
    # everything between today and its start before reaching it — a shallow
    # 10-day-wide slice sitting 140 days back needs ~30 pages, not ~4. Using
    # the slice's own width here made every page land after `end`, get
    # discarded by the date filter, and every symbol come back with zero rows
    # — silently, with no error, indistinguishable from "TDX has nothing here"
    # until traced back to a raw wire probe.
    trading_days = max(1, _approx_trading_days(config, start, trade_date))
    max_pages = pages_for_window(frequency, trading_days)

    logger.info(
        "%s: %d symbol(s) %s, %s..%s (~%d trading days, ≤%d page(s)/symbol)",
        dataset,
        len(symbols),
        frequency,
        start,
        end,
        trading_days,
        max_pages,
    )

    writer = StagingWriter(config.staging_root)
    rate_limit = config.tdx_rate_limit_spec()
    written = 0
    failed: list[str] = []
    with_rows: set[str] = set()

    # 日期级 TDX 回填的期望交易日表：一次算好传给每个批次。日历不可用
    # 时保持旧的按码兜底，不猜日期。
    try:
        expected_dates = list_trading_dates(config, start, end)
    except Exception as exc:  # noqa: BLE001 — 日历缺失不该拦住抓取
        logger.warning("%s: trading calendar unavailable (%s); date-level TDX fill disabled", dataset, exc)
        expected_dates = None

    for index in range(0, len(symbols), _BATCH_SYMBOLS):
        chunk = symbols[index : index + _BATCH_SYMBOLS]
        try:
            df, chunk_failed, _ = _fetch_minute_bars_with_priority(
                chunk,
                start,
                end,
                dataset=dataset,
                frequency=frequency,
                rate_limit=rate_limit,
                backfill=backfill_of(config).active,
                config=config,
                max_pages=max_pages,
                workers=config.minute_bars_fetch_workers,
                expected_dates=expected_dates,
            )
        except Exception as exc:  # noqa: BLE001 — recorded, sweep continues
            # A batch failing outright (e.g. a connect timeout after hundreds
            # of prior reconnects on a full-market sweep) must cost this batch,
            # not the whole step — the same contract as a single symbol's
            # failure, just at a coarser grain. None of these symbols got a
            # chance to succeed or fail individually, so all of them count as
            # failed rather than silently vanishing from the totals.
            logger.warning(
                "%s: batch of %d symbol(s) failed outright (%s..%s): %s",
                dataset,
                len(chunk),
                chunk[0],
                chunk[-1],
                exc,
            )
            failed.extend(chunk)
            continue
        failed.extend(chunk_failed)
        if df.is_empty():
            continue
        df = _validate_minute_batch(df, chunk, start, end, frequency)
        with_rows.update(df["symbol"].unique().to_list())
        writer.write_batch(dataset, run_id, f"intraday-{index // _BATCH_SYMBOLS:04d}", df)
        written += df.height
        logger.info(
            "%s: %d/%d symbols, %d rows staged",
            dataset,
            min(index + _BATCH_SYMBOLS, len(symbols)),
            len(symbols),
            written,
        )

    # A symbol can come back empty without failing: a name suspended for the
    # whole window genuinely has no intraday bars. That is the right answer, but
    # it is indistinguishable from a silent fetch hole unless the count is
    # reported, so record both rather than only the failures.
    failed = sorted(set(failed))
    silent_symbols = sorted(set(symbols) - with_rows - set(failed))
    result: dict = {
        "rows_read": written,
        "rows_written": written,
        "symbols": len(symbols),
        "symbols_with_rows": len(with_rows),
        "failed_symbols": len(failed),
        "failed_symbol_names": failed,
        "empty_symbol_names": silent_symbols,
        # The engine persists source_metrics in the run manifest. Keep the
        # entire retry scope there, including empty responses that still need
        # daily-bar/suspension evidence, rather than only a five-name log sample.
        "source_metrics": {
            "tdx_protocol": {
                "frequency": frequency,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "failed_symbols": failed,
                "empty_symbols": silent_symbols,
            }
        },
        "note": f"{frequency} {start}..{end} scope={config.minute_bars_scope}",
    }
    silent = len(silent_symbols)
    if silent > 0:
        logger.info(
            "%s: %d symbol(s) returned no bars without erroring "
            "(suspended for the whole window, or never traded it)",
            dataset,
            silent,
        )
    if failed:
        result["context_updates"] = {
            "audit_findings": [
                {
                    "dataset": dataset,
                    "severity": "warning",
                    "check": "minute_bars_symbol_fetch",
                    "message": (
                        f"{len(failed)}/{len(symbols)} symbol(s) returned no {frequency} "
                        f"bars for {start}..{end} (e.g. {', '.join(failed[:5])})"
                    ),
                }
            ]
        }
    if written == 0 and symbols:
        # The socket can stay connected while a host returns empty pages for
        # an entire sweep. The existing all-empty guard already fails this
        # attempt; make a later retry recheck reachability instead of reusing
        # the process's cached host indefinitely. Do not retry here or turn
        # empty responses into synthetic suspension evidence.
        reset_tdx_server_cache()
        raise SourceUnavailableError(
            f"{dataset}: no rows for any of {len(symbols)} symbol(s) over {start}..{end} "
            "— check TDX reachability and that the window is inside the source horizon"
        )
    return result


def _register_intraday_steps() -> None:
    """One step per registered intraday dataset, named after the dataset.

    Generated rather than written out so that adding a frequency stays a single
    registry entry. The step name must equal the dataset name — `cne backfill
    <dataset>` and the compact/watermark plumbing both key on that.
    """
    for frequency, dataset in sorted(intraday_datasets().items()):

        def _step(
            config: Config,
            trade_date: date,
            run_id: str,
            context: dict,
            *,
            _dataset: str = dataset,
            _frequency: str = frequency,
        ) -> dict:
            return capture_intraday_bars(
                config, trade_date, run_id, dataset=_dataset, frequency=_frequency
            )

        _step.__name__ = f"step_{dataset}"
        _step.__doc__ = f"Capture {frequency} bars for the configured scope (opt-in)."
        register_step(dataset, group="intraday", depends_on=["instruments"])(_step)


_register_intraday_steps()


def _approx_trading_days(config: Config, start: date, end: date) -> int:
    """Trading days in [start, end] from the authoritative calendar."""
    from cnequity.steps.common import list_trading_dates

    return max(1, len(list_trading_dates(config, start, end)))


def resolve_scope(config: Config) -> list[str]:
    from cnequity.query.intraday_scope import resolve_scope as read_scope

    return read_scope(config, all_symbols=lambda: load_symbols(config))
