"""Withdraw a delist stamp that a first-hand bar contradicts.

A new listing the bar source has not published yet has no bar history at all,
so compaction once read that silence as "stopped trading" and stamped a
delisting: three October 2026 IPOs were stamped 2026-10-24/25 while both the
security master and the vendor kline showed them trading every session. The
stamp then filtered them out of every later fetch, so the gap could never heal
by itself.

Two steps, in this order:

1. :func:`repair_bars_after_stamp` fetches the missing sessions for the named
   stamped symbols from EastMoney and publishes ``daily_bars``. It never
   reaches the QMT bridge, and it never overwrites a key the lake already has.
2. :func:`repair_live_delist_stamps` clears ``instruments.delist_date`` where a
   positive-volume bar now exists after it. A stamp nothing contradicts keeps
   its date.

Neither step invents a value: the bar is the evidence, and the cleared date is
the absence of evidence, not a filled-in guess.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from cnequity.domain.contracts import contract_fingerprint, dataset_contract
from cnequity.domain.schemas import with_provenance
from cnequity.meta_layout import lake_dir
from equitylake_core.lock import lake_mutation_lock
from cnequity.quality.publication import check_repair_publication
from cnequity.domain.schemas import DATASET_SCHEMAS
from cnequity.query.parquet_scan import scan_dataset
from cnequity.storage.repairs.publish import publish_staged
from cnequity.storage.parquet import StagingWriter, compact_dataset
from cnequity.storage.read_context import ReadContext
from cnequity.storage.revisions import RevisionStore


def _to_contract(frame: pl.DataFrame, dataset: str) -> pl.DataFrame:
    """Cast the columns this repair rewrites back to the dataset's contract dtypes."""
    schema = DATASET_SCHEMAS.get(dataset) or {}
    keep = [(name, dtype) for name, dtype in schema.items() if name in frame.columns]
    if not keep:
        return frame
    return frame.select([pl.col(name).cast(dtype) for name, dtype in keep])

SOURCE = "eastmoney"
_BAR_COLUMNS = ("symbol", "trade_date", "open", "high", "low", "close", "volume", "amount")


def stamped_symbols(
    config, context, *, start: date | None = None, end: date | None = None, symbols=None
) -> pl.DataFrame:
    """``symbol / asset_type / delist_date`` for the stamps this repair may touch."""
    try:
        frame = (
            scan_dataset(config, "instruments", context=context)
            .select("symbol", "asset_type", "delist_date")
            .filter(pl.col("delist_date").is_not_null())
            .collect()
        )
    except FileNotFoundError:
        return pl.DataFrame(
            schema={"symbol": pl.Utf8, "asset_type": pl.Utf8, "delist_date": pl.Date}
        )
    if symbols is not None:
        frame = frame.filter(pl.col("symbol").is_in(list(symbols)))
    if start is not None:
        frame = frame.filter(pl.col("delist_date") >= start)
    if end is not None:
        frame = frame.filter(pl.col("delist_date") <= end)
    return frame.sort("symbol")


def _existing_keys(config, context, symbols: list[str]) -> pl.DataFrame:
    if not symbols:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "trade_date": pl.Date})
    try:
        return (
            scan_dataset(config, "daily_bars", context=context)
            .select("symbol", "trade_date")
            .filter(pl.col("symbol").is_in(symbols))
            .collect()
        )
    except FileNotFoundError:
        return pl.DataFrame(schema={"symbol": pl.Utf8, "trade_date": pl.Date})


def repair_bars_after_stamp(
    config,
    *,
    start: date,
    end: date,
    symbols=None,
    apply: bool = False,
    sample: int = 15,
    fetch=None,
) -> dict:
    """Fetch and publish the sessions a stamped symbol is missing.

    Only names that already carry a ``delist_date`` inside ``[start, end]`` are
    fetched: the repair exists to heal a stamp, not to backfill the market.
    Keys the lake already holds are kept as they are — a second source must not
    replace a primary row it was not asked to review.
    """
    if end < start:
        raise ValueError("end must not be before start")
    context = ReadContext.capture(config, ("instruments", "daily_bars"), {})
    targets = stamped_symbols(config, context, start=start, end=end, symbols=symbols)
    names = sorted(targets["symbol"].to_list())
    report = {
        "applied": False,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "source": SOURCE,
        "stamped_symbols": names,
        "stamped_by_date": {
            symbol: str(day)
            for symbol, day in sorted(
                zip(targets["symbol"], targets["delist_date"], strict=True)
            )
        },
    }
    if not names:
        report.update(rows=0, sessions=0, skipped_existing=0, written_symbols=[])
        return report
    if not apply:
        report.update(
            rows=None,
            sessions=None,
            skipped_existing=None,
            written_symbols=[],
            note="preview: no network request and no write",
        )
        return report

    fetcher = fetch
    if fetcher is None:
        from cnequity.datasets.daily_bars.sina import fetch_daily_bars_sina

        def fetcher(syms, lo, hi):  # noqa: F811 - default Sina fetch
            frames = [
                fetch_daily_bars_sina(sym, start=lo, end=hi, config=config) for sym in syms
            ]
            frames = [frame for frame in frames if frame is not None and not frame.is_empty()]
            return pl.concat(frames) if frames else pl.DataFrame()

    with lake_mutation_lock(lake_dir(config.meta_root)):
        context = ReadContext.capture(config, ("instruments", "daily_bars"), {})
        targets = stamped_symbols(config, context, start=start, end=end, symbols=symbols)
        names = sorted(targets["symbol"].to_list())
        if not names:
            report.update(rows=0, written_symbols=[])
            return report
        fetched = fetcher(names, start, end)
        if fetched is None or fetched.is_empty():
            report.update(rows=0, written_symbols=[], fetched=0)
            return report
        fetched = (
            fetched.select([c for c in _BAR_COLUMNS if c in fetched.columns])
            .with_columns(
                pl.col("trade_date").cast(pl.Date),
                pl.col("volume").cast(pl.Int64, strict=False),
            )
            .filter(
                pl.col("symbol").is_in(names)
                & (pl.col("trade_date") >= start)
                & (pl.col("trade_date") <= end)
            )
            .unique(subset=["symbol", "trade_date"], keep="last")
        )
        if "pre_close" not in fetched.columns:
            # EastMoney's kline does not carry the previous close; the column
            # stays null rather than being copied from today's open.
            fetched = fetched.with_columns(pl.lit(None, dtype=pl.Float64).alias("pre_close"))
        existing = _existing_keys(config, context, names)
        if not existing.is_empty():
            fetched = fetched.join(
                existing.with_columns(pl.lit(True).alias("_present")),
                on=["symbol", "trade_date"],
                how="left",
            ).filter(pl.col("_present").is_null()).drop("_present")
        report["fetched"] = int(fetched.height)
        if fetched.is_empty():
            report.update(rows=0, written_symbols=[], skipped_existing=0)
            return report
        rows = with_provenance(fetched.sort(["trade_date", "symbol"]), source=SOURCE, data_version="v1")
        report.update(
            rows=rows.height,
            written_symbols=sorted(rows["symbol"].unique().to_list()),
            skipped_existing=int(existing.height),
        )
        run_id = "live-delist-bars-" + uuid4().hex
        store = RevisionStore(config.meta_root, config.curated_root, config.derived_root)
        published = publish_staged(
            config,
            store,
            "daily_bars",
            _to_contract(rows, "daily_bars"),
            run_id=run_id,
            metadata={
                "reason": "bars_after_unproven_delist_stamp",
                **{k: v for k, v in report.items() if k != "applied"},
            },
            partition_col="trade_date",
        )
        if published is None:
            raise RuntimeError("bars-after-stamp repair produced no revision")
        report.update(applied=True, revision=published["revision"])
        return report


def last_printed(config, context, symbols: list[str]) -> dict[str, date]:
    """``symbol -> last positive-volume session`` in the committed lake."""
    if not symbols:
        return {}
    try:
        frame = (
            scan_dataset(config, "daily_bars", context=context)
            .filter(pl.col("symbol").is_in(symbols) & (pl.col("volume") > 0))
            .group_by("symbol")
            .agg(pl.col("trade_date").max())
            .collect()
        )
    except FileNotFoundError:
        return {}
    return {row["symbol"]: row["trade_date"] for row in frame.iter_rows(named=True)}


def repair_live_delist_stamps(config, *, apply: bool = False, sample: int = 15) -> dict:
    """Clear ``instruments.delist_date`` where a later positive-volume bar exists."""
    context = ReadContext.capture(config, ("instruments", "daily_bars"), {})
    stamps = stamped_symbols(config, context)
    names = sorted(stamps["symbol"].to_list())
    printed = last_printed(config, context, names)
    clears = {
        row["symbol"]: str(row["delist_date"])
        for row in stamps.iter_rows(named=True)
        if printed.get(row["symbol"]) is not None
        and printed[row["symbol"]] > row["delist_date"]
    }
    report = {
        "applied": False,
        "rows": len(clears),
        "stamped": len(names),
        "cleared": clears,
        "kept": sorted(set(names) - set(clears)),
        "sample": sorted(clears)[:sample],
    }
    if not apply or not clears:
        return report
    with lake_mutation_lock(lake_dir(config.meta_root)):
        context = ReadContext.capture(config, ("instruments", "daily_bars"), {})
        stamps = stamped_symbols(config, context)
        printed = last_printed(config, context, sorted(stamps["symbol"].to_list()))
        clears = {
            row["symbol"]: str(row["delist_date"])
            for row in stamps.iter_rows(named=True)
            if printed.get(row["symbol"]) is not None
            and printed[row["symbol"]] > row["delist_date"]
        }
        report.update(rows=len(clears), cleared=clears, sample=sorted(clears)[:sample])
        if not clears:
            return report
        rows = (
            scan_dataset(config, "instruments", context=context)
            .filter(pl.col("symbol").is_in(list(clears)))
            .collect()
            .with_columns(
                pl.lit(None, dtype=pl.Date).alias("delist_date"),
                pl.lit(datetime.now(timezone.utc)).alias("fetched_at"),
            )
        )
        run_id = "live-delist-stamps-" + uuid4().hex
        store = RevisionStore(config.meta_root, config.curated_root, config.derived_root)
        published = publish_staged(
            config,
            store,
            "instruments",
            _to_contract(rows, "instruments"),
            run_id=run_id,
            metadata={
                "reason": "delist_stamp_contradicted_by_bar",
                **{k: v for k, v in report.items() if k != "applied"},
            },
            partition_col=None,
        )
        if published is None:
            raise RuntimeError("live delist stamp repair produced no revision")
        report.update(applied=True, revision=published["revision"])
        return report
