"""BigQMT bridge routes for bar repairs and index bars.

Fork-only module kept from the pre-0.24 monolithic ``bars`` step. It preserves
the QMT-first behaviour on top of the upstream package layout:

* ``_supplement_bj_amounts_from_qmt`` / ``_repair_bj_amounts_from_qmt`` —
  fill stored Sina rows' turnover from the terminal bridge after the same
  OHLC/volume gate;
* ``repair_bj_bars_from_qmt`` — stage missing Beijing bars as an anti-join
  against curated keys;
* ``fetch_index_bars_with_priority`` — QMT first for index bars, TDX only for
  the symbol/date gaps QMT does not serve.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from cnequity_qmt import bridge as qmt_bridge
from cnequity.datasets.index_bars.source import fetch_index_bars
from cnequity.domain.schemas import normalize_with_source
from cnequity.config import Config
from cnequity.domain.canonical import dedupe_by_primary_key
from cnequity.domain.frames import with_columns_unless_blank
from cnequity.domain.symbols import filter_ingest_universe
import logging

logger = logging.getLogger(__name__)


def _supplement_bj_amounts_from_qmt(
    config: Config,
    merged: pl.DataFrame,
    *,
    start: date,
    end: date,
) -> tuple[pl.DataFrame, list[dict]]:
    """Fill Beijing Sina rows with QMT turnover after the same-session gate.

    Delisted BJ codes often disappear from TDX, but the terminal bridge can
    still serve them.  Like the TDX pass, only ``amount`` changes: OHLC must
    match exactly and volume must be within one lot.
    """
    from cnequity.steps.bars.amounts import (
        _BJ_AMOUNT_REPAIR_BATCH,
        _BJ_AMOUNT_REPAIR_LOT,
    )

    symbols = sorted(set(merged.get_column("symbol").to_list()))
    if not symbols:
        return merged, []
    frames: list[pl.DataFrame] = []
    failed: list[str] = []
    for index in range(0, len(symbols), _BJ_AMOUNT_REPAIR_BATCH):
        chunk = symbols[index : index + _BJ_AMOUNT_REPAIR_BATCH]
        try:
            frame = qmt_bridge.fetch_daily_bars_qmt(chunk, start, end, config=config)
        except Exception as exc:  # noqa: BLE001 — stored rows stay untouched
            logger.warning(
                "QMT Beijing amount supplement failed for %d symbol(s): %s",
                len(chunk),
                exc,
            )
            failed.extend(chunk)
            continue
        if not frame.is_empty():
            frames.append(
                frame.select(
                    "symbol", "trade_date", "open", "high", "low", "close", "volume", "amount"
                )
            )
    findings: list[dict] = []
    if failed:
        findings.append(
            {
                "dataset": "daily_bars",
                "severity": "info",
                "check": "daily_bars_qmt_amount_unavailable",
                "message": (
                    f"QMT served no Beijing history for {len(failed)} symbol(s) over {start}..{end}"
                ),
                "source": "qmt_bridge",
                "source_limited": True,
            }
        )
    if not frames:
        return merged, findings
    qmt = pl.concat(frames, how="vertical").rename(
        {
            "open": "_qmt_open",
            "high": "_qmt_high",
            "low": "_qmt_low",
            "close": "_qmt_close",
            "volume": "_qmt_volume",
            "amount": "_qmt_amount",
        }
    )
    if "source" not in merged.columns:
        merged = with_columns_unless_blank(merged, pl.lit("sina").alias("source"))
    joined = merged.join(qmt, on=["symbol", "trade_date"], how="left")
    prices_match = pl.all_horizontal(
        ((pl.col(left) - pl.col(right)).abs() <= 0.005)
        for left, right in (
            ("open", "_qmt_open"),
            ("high", "_qmt_high"),
            ("low", "_qmt_low"),
            ("close", "_qmt_close"),
        )
    )
    within_a_lot = (pl.col("volume") - pl.col("_qmt_volume")).abs() < _BJ_AMOUNT_REPAIR_LOT
    supplement = (
        pl.col("_qmt_amount").is_not_null()
        & pl.col("amount").is_null()
        & prices_match
        & within_a_lot
    )
    rejected = joined.filter(pl.col("_qmt_amount").is_not_null() & ~(prices_match & within_a_lot))
    unserved = joined.filter(pl.col("_qmt_amount").is_null())
    supplemented = joined.filter(supplement)
    updated = joined.with_columns(
        pl.when(supplement).then(pl.col("_qmt_amount")).otherwise(pl.col("amount")).alias("amount"),
        pl.when(supplement).then(pl.lit("qmt_bridge")).otherwise(pl.col("source")).alias("source"),
    ).drop("_qmt_open", "_qmt_high", "_qmt_low", "_qmt_close", "_qmt_volume", "_qmt_amount")
    if supplemented.height:
        findings.append(
            {
                "dataset": "daily_bars",
                "severity": "info",
                "check": "daily_bars_qmt_amount_supplement",
                "message": (
                    f"QMT supplied amount for {supplemented.height} Beijing row(s) over "
                    f"{start}..{end} after exact OHLC matching"
                ),
                "source": "qmt_bridge",
                "rows_supplemented": supplemented.height,
                "symbols_supplemented": supplemented.get_column("symbol").n_unique(),
            }
        )
    if unserved.height:
        findings.append(
            {
                "dataset": "daily_bars",
                "severity": "info",
                "check": "daily_bars_qmt_amount_unserved",
                "message": (
                    f"QMT served no row for {unserved.height} Beijing key(s) over {start}..{end}; "
                    "those rows keep their null amount"
                ),
                "source": "qmt_bridge",
                "source_limited": True,
                "rows_unserved": unserved.height,
            }
        )
    if rejected.height:
        findings.append(
            {
                "dataset": "daily_bars",
                "severity": "warning",
                "check": "daily_bars_qmt_amount_mismatch",
                "message": (
                    f"QMT disagreed on price or volume for {rejected.height} Beijing row(s) over "
                    f"{start}..{end}; those rows keep their null amount"
                ),
                "source": "qmt_bridge",
                "rows_rejected": rejected.height,
            }
        )
    return updated, findings


def _repair_bj_amounts_from_qmt(
    config: Config,
    start: date,
    end: date,
    run_id: str,
    *,
    symbols: list[str] | None,
) -> dict:
    """Stage QMT-backed turnover for stored Sina rows the other repairs miss.

    Beijing rows were the original scope; SH/SZ rows join them because the
    wire-adjacent fallbacks each have a hole — TDX serves no fund bars
    (163907/164902 LOF 2025-03-12 measured), baostock carries no funds, and
    the daily backfill's anti-join never overwrites a stored row. QMT is the
    terminal authority for all three boards.
    """
    from cnequity.query.parquet_scan import scan_dataset
    from cnequity.steps.http_common import write_fetched

    rows_read = rows_written = 0
    findings: list[dict] = []
    from cnequity.steps.bars._base import _yearly_slices

    for index, (lo, hi) in enumerate(_yearly_slices(start, end)):
        current = scan_dataset(
            config,
            "daily_bars",
            partition_col="trade_date",
            start=lo,
            end=hi,
            symbols=symbols,
        ).collect()
        if current.is_empty():
            continue
        candidate = dedupe_by_primary_key(current, "daily_bars").filter(
            pl.col("amount").is_null()
            & (pl.col("source") == "sina")
            & pl.col("symbol").str.slice(-3).is_in([".BJ", ".SZ", ".SH"])
        )
        if candidate.is_empty():
            continue
        rows_read += candidate.height
        updated, slice_findings = _supplement_bj_amounts_from_qmt(
            config, candidate, start=lo, end=hi
        )
        findings.extend(slice_findings)
        changed = updated.filter(
            pl.col("amount").is_not_null() & (pl.col("source") == "qmt_bridge")
        )
        if changed.is_empty():
            continue
        out = write_fetched(
            config,
            run_id,
            "daily_bars",
            changed,
            source="qmt_bridge",
            batch_id=f"qmt-amount-repair-{index:04d}",
        )
        rows_written += int(out.get("rows_written", 0))
        logger.info(
            "QMT amount repair %s..%s: %d/%d row(s) supplied",
            lo,
            hi,
            changed.height,
            candidate.height,
        )
    result: dict = {"rows_read": rows_read, "rows_written": rows_written}
    if findings:
        result["context_updates"] = {"audit_findings": findings}
        if any(f.get("severity") == "warning" for f in findings):
            result["status"] = "warning"
    return result


def repair_bj_bars_from_qmt(
    config: Config,
    start: date,
    end: date,
    run_id: str,
    *,
    symbols: list[str] | None,
) -> dict:
    """Stage missing Beijing daily bars observed by the BigQMT bridge.

    This is deliberately an anti-join against curated keys: a bar the lake
    already holds is never re-staged merely because QMT returned it again.
    Rows outside the instrument listing span and zero-volume placeholders are
    not admitted as coverage.
    """
    from cnequity.query.parquet_scan import scan_dataset
    from cnequity.steps.common import instrument_metadata, load_symbols
    from cnequity.steps.http_common import write_fetched

    from cnequity.steps.bars import bar_scope

    target = sorted(
        symbol
        for symbol in (
            bar_scope._resolve_daily_bar_scope(config, symbols)
            if symbols
            else filter_ingest_universe(load_symbols(config), config.ingest_universe)
        )
        if symbol.endswith(".BJ")
    )
    if not target:
        raise RuntimeError("QMT bars repair needs at least one Beijing symbol in scope")

    try:
        existing = (
            scan_dataset(
                config,
                "daily_bars",
                partition_col="trade_date",
                start=start,
                end=end,
                symbols=target,
            )
            .select("symbol", "trade_date")
            .unique()
            .collect()
        )
    except FileNotFoundError:
        existing = pl.DataFrame(schema={"symbol": pl.Utf8, "trade_date": pl.Date})

    fresh = qmt_bridge.fetch_daily_bars_qmt(target, start, end, config=config)
    rows_read = fresh.height
    if fresh.is_empty():
        return {
            "rows_read": 0,
            "rows_written": 0,
            "usable_result": False,
            "context_updates": {
                "audit_findings": [
                    {
                        "dataset": "daily_bars",
                        "severity": "info",
                        "check": "daily_bars_qmt_bars_unavailable",
                        "message": (
                            f"QMT served no Beijing bars for {len(target)} symbol(s) "
                            f"over {start}..{end}"
                        ),
                        "source": "qmt_bridge",
                        "source_limited": True,
                    }
                ]
            },
        }

    metadata = (
        instrument_metadata(config)
        .filter(pl.col("symbol").is_in(target) & pl.col("list_date").is_not_null())
        .select("symbol", "list_date", "delist_date", "asset_type")
    )
    if metadata.is_empty():
        candidates = fresh.clear()
    else:
        candidates = fresh.join(metadata, on="symbol", how="inner").filter(
            (pl.col("volume") > 0)
            & pl.col("amount").is_finite()
            & (pl.col("amount") > 0)
            & (pl.col("trade_date") >= pl.col("list_date"))
            & (pl.col("delist_date").is_null() | (pl.col("trade_date") < pl.col("delist_date")))
        )
    missing = candidates.join(existing, on=["symbol", "trade_date"], how="anti")
    if missing.is_empty():
        return {
            "rows_read": rows_read,
            "rows_written": 0,
            "usable_result": False,
            "context_updates": {
                "audit_findings": [
                    {
                        "dataset": "daily_bars",
                        "severity": "info",
                        "check": "daily_bars_qmt_bars_already_covered",
                        "message": (
                            f"QMT returned {rows_read} Beijing row(s) over {start}..{end}; "
                            "no keys were missing from curated storage"
                        ),
                        "source": "qmt_bridge",
                    }
                ]
            },
        }

    out = write_fetched(
        config,
        run_id,
        "daily_bars",
        missing,
        source="qmt_bridge",
        batch_id="qmt-bj-bars-repair-0000",
    )
    rows_written = int(out.get("rows_written", 0))
    return {
        "rows_read": rows_read,
        "rows_written": rows_written,
        "usable_result": rows_written > 0,
        "context_updates": {
            "audit_findings": [
                {
                    "dataset": "daily_bars",
                    "severity": "info",
                    "check": "daily_bars_qmt_bars_repair",
                    "message": (
                        f"QMT supplied {rows_written} missing Beijing bar(s) over {start}..{end}"
                    ),
                    "source": "qmt_bridge",
                    "rows_supplemented": rows_written,
                    "symbols_supplemented": missing.get_column("symbol").n_unique(),
                }
            ]
        },
    }


def fetch_index_bars_with_priority(
    symbols: list[str],
    start: date,
    end: date,
    *,
    rate_limit,
    backfill: bool,
    config: Config,
    allow_partial: bool = False,
) -> tuple[pl.DataFrame, str]:
    """Prefer the local QMT bridge; TDX covers only missing index symbol/date gaps."""
    if not getattr(config, "qmt_bridge_enabled", False) or config.tdx_allow_mock:
        df = fetch_index_bars(
            start,
            end,
            rate_limit=rate_limit,
            allow_mock=config.tdx_allow_mock,
            backfill=backfill,
            allow_partial=allow_partial,
            config=config,
        )
        return normalize_with_source(df, "tdx_protocol", dataset="index_bars"), "tdx_protocol"

    try:
        qmt_df = qmt_bridge.fetch_index_bars_qmt(symbols, start, end, config=config)
    except Exception as exc:
        logger.warning("QMT index bars failed; falling back to TDX: %s", exc)
        qmt_df = pl.DataFrame()

    if qmt_df.is_empty():
        df = fetch_index_bars(
            start,
            end,
            rate_limit=rate_limit,
            allow_mock=False,
            backfill=backfill,
            allow_partial=allow_partial,
            config=config,
        )
        return normalize_with_source(df, "tdx_protocol", dataset="index_bars"), "tdx_protocol"

    from cnequity.steps.common import list_trading_dates

    try:
        sessions = list_trading_dates(config, start, end)
    except Exception as exc:
        logger.warning("Trading calendar unavailable for QMT index-bars diff: %s", exc)
        sessions = []

    # A symbol has no bars before it was listed; QMT naturally has none there, and
    # asking the fallback source for those sessions only produces empty answers.
    first_bar: dict[str, date] = {}
    if not qmt_df.is_empty():
        for row in (
            qmt_df.group_by("symbol")
            .agg(pl.col("trade_date").min().alias("first"))
            .iter_rows(named=True)
        ):
            first_bar[row["symbol"]] = row["first"]

    def _missing_on(session: date, observed: set[str]) -> list[str]:
        return [
            symbol
            for symbol in symbols
            if symbol not in observed
            and (symbol not in first_bar or session >= first_bar[symbol])
        ]

    if not sessions:
        observed = set(qmt_df["symbol"].unique().to_list())
        missing = _missing_on(start, observed)
        gap_specs = [(start, end, missing)] if missing else []
    else:
        gap_specs = []
        for session in sessions:
            observed = set(
                qmt_df.filter(pl.col("trade_date") == session)
                .get_column("symbol")
                .unique()
                .to_list()
            )
            missing = _missing_on(session, observed)
            if missing:
                gap_specs.append((session, session, missing))

    fallback_frames: list[pl.DataFrame] = []
    if gap_specs:
        # One round trip for the whole gap. The old per-session loop asked TDX once
        # per missing session, and a symbol the source cannot answer for costs
        # three server rotations every time: 000688.SH over a six-month window
        # meant ~200 rotations and an hour of warnings. The answer is the same
        # every call, so ask once and let the step record what stays missing.
        wanted = pl.DataFrame(
            {
                "symbol": [symbol for _s, _e, miss in gap_specs for symbol in miss],
                "trade_date": [s for s, _e, miss in gap_specs for _symbol in miss],
            }
        ).unique()
        gap_start = min(s for s, _e, _miss in gap_specs)
        gap_end = max(e for _s, e, _miss in gap_specs)
        try:
            fallback_df = fetch_index_bars(
                gap_start,
                gap_end,
                rate_limit=rate_limit,
                allow_mock=False,
                backfill=backfill,
                allow_partial=allow_partial,
                config=config,
            )
        except Exception as exc:
            logger.warning(
                "TDX index-bars gap fill failed for %s..%s (%d session(s), %d symbol(s)): %s",
                gap_start,
                gap_end,
                len(gap_specs),
                wanted["symbol"].n_unique(),
                exc,
            )
            fallback_df = pl.DataFrame()
        if not fallback_df.is_empty():
            fallback_df = fallback_df.join(
                wanted, on=["symbol", "trade_date"], how="semi"
            )
            if not fallback_df.is_empty():
                fallback_frames.append(
                    normalize_with_source(fallback_df, "tdx_protocol", dataset="index_bars")
                )

    if not fallback_frames:
        return qmt_df, "qmt_bridge"
    combined = pl.concat([qmt_df, *fallback_frames], how="diagonal_relaxed")
    return dedupe_by_primary_key(combined, "index_bars"), "mixed"
