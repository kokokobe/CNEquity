"""Read path of the ``st_history`` interval reference table.

ST is an interval label, not a per-day fact. ``fill_null(False)`` on the daily
snapshot was the only place the flag was answered, so the intervals are kept
once and applied when read: a symbol is ST on ``D`` when one of its
[left-closed, right-open) ranges covers ``D``.

This module is the query-layer half: reading the curated table and merging its
coverage into a frame's ``risk_warning``. The receipt/report half lives in
``cnequity.quality.st_history``, which imports the pieces here (a downward
import). Everything below uses only storage/domain primitives, so the read
exit can merge intervals without reaching up into ``quality``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from cnequity.config import Config
from cnequity.domain.canonical import dedupe_by_primary_key
from cnequity.query.parquet_scan import collect_parquet_root, dataset_has_parquet
from cnequity.storage.read_context import ReadContext, read_root

#: The columns the row digest covers; a table without them cannot be signed.
ST_HISTORY_DIGEST_COLUMNS = ("symbol", "label", "start_date", "end_date")


def _config(data_root: Config | str | Path) -> Config:
    if isinstance(data_root, Config):
        return data_root
    return Config(data_root=Path(data_root).expanduser().resolve())


def _read_curated(config: Config, read_context: ReadContext | None) -> pl.DataFrame | None:
    """Curated interval table, deduped by primary key; ``None`` when it is absent."""
    root = read_root(config, "st_history", read_context)
    if not dataset_has_parquet(root, committed=False):
        return None
    try:
        frame = collect_parquet_root(root, hive=False, committed=False)
    except (FileNotFoundError, OSError):
        return None
    return dedupe_by_primary_key(frame, "st_history")


def read_st_history(
    data_root: Config | str | Path, *, read_context: ReadContext | None = None
) -> pl.DataFrame | None:
    """Read the curated ``st_history`` table; ``None`` when the dataset has no data."""
    return _read_curated(_config(data_root), read_context)


def _canonical_hash(value: Any) -> str:
    """SHA-256 of the canonically serialized value (sorted keys, tight separators)."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def st_history_rows_digest(frame: pl.DataFrame) -> str:
    """Canonical row digest: the four interval columns, sorted, then hashed."""
    rows = (
        frame.select(list(ST_HISTORY_DIGEST_COLUMNS))
        .with_columns(
            pl.col("start_date").cast(pl.Utf8),
            pl.col("end_date").cast(pl.Utf8),
        )
        .sort(list(ST_HISTORY_DIGEST_COLUMNS))
        .to_dicts()
    )
    return _canonical_hash(rows)


def covered_rows(df: pl.DataFrame, intervals: pl.DataFrame) -> pl.DataFrame:
    """The distinct ``(symbol, trade_date)`` pairs an interval covers.

    Intervals are [start_date, end_date); a NULL ``end_date`` is still in force.
    Both the read-time merge below and any caller that needs the covered set
    (the universe filter's status merge) go through this one expression, so
    the interval semantics cannot drift between them.
    """
    return (
        df.select("symbol", "trade_date")
        .unique()
        .join(
            intervals.select("symbol", "start_date", "end_date"),
            on="symbol",
            how="inner",
        )
        .filter(pl.col("start_date") <= pl.col("trade_date"))
        .filter(pl.col("end_date").is_null() | (pl.col("trade_date") < pl.col("end_date")))
        .select("symbol", "trade_date")
        .unique()
    )


def apply_st_history(
    df: pl.DataFrame,
    data_root: Config | str | Path,
    *,
    read_context: ReadContext | None = None,
) -> pl.DataFrame:
    """OR interval coverage into ``risk_warning``; other columns are untouched.

    An explicit ``False`` snapshot under a covered date flips to ``True``: the
    announcement outranks the board observation. An uncovered ``NULL`` stays
    ``NULL`` — "the snapshot did not observe this row" must survive as the
    ST-unknown disclosure the strict gates already consume. Only a frame with
    no ``risk_warning`` column at all has one synthesized as ``False`` (there
    is no observation to preserve).
    """
    if "symbol" not in df.columns or "trade_date" not in df.columns:
        return df
    frame = _read_curated(_config(data_root), read_context)
    if frame is None or frame.is_empty():
        return df

    out = df
    if "risk_warning" not in out.columns:
        out = out.with_columns(pl.lit(False).cast(pl.Boolean).alias("risk_warning"))
    covered = covered_rows(out, frame).with_columns(pl.lit(True).alias("__st_covered"))
    out = out.join(covered, on=["symbol", "trade_date"], how="left")
    return out.with_columns(
        pl.when(pl.col("__st_covered").fill_null(False))
        .then(pl.lit(True))
        .otherwise(pl.col("risk_warning"))
        .alias("risk_warning")
    ).drop("__st_covered")
