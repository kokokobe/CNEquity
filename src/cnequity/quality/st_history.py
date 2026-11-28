"""``st_history``: ST interval reference table, table-level receipt and read-time merge.

ST is an interval label, not a per-day fact. ``fill_null(False)`` on the daily
snapshot was the only place the flag was answered, so the intervals are kept
once and applied when read: a symbol is ST on ``D`` when one of its
[left-closed, right-open) ranges covers ``D``. Coverage is proven once, per
table, by a receipt that names the symbol set and hashes the row set — it does
not expire when the calendar advances, only when the universe or the table
changes.

``apply_st_history`` is the read-time half: it ORs the interval coverage into
``risk_warning``. An explicit ``False`` snapshot is still flipped to ``True``
(the announcement outranks the board observation); those rows are counted,
not hidden, by ``st_history_evidence_report``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from cnequity.config import Config
from cnequity.domain.canonical import dedupe_by_primary_key
from cnequity.quality.st_coverage import _atomic_json, _canonical_hash, symbol_scope_hash
from cnequity.query.parquet_scan import collect_parquet_root, dataset_has_parquet
from cnequity.storage.read_context import ReadContext, read_root

ST_HISTORY_CLAIM = "st_history"
ST_HISTORY_SCHEMA_VERSION = 1
ST_HISTORY_SOURCE = "qmt"
ST_HISTORY_UNIVERSE = "all_a_sh_sz"
#: 沿用适配器已钉死的 canary：该标的必然有 ST 历史，空返回即终端的 ST 数据未下载。
ST_HISTORY_CANARY = "000004.SZ"
ST_HISTORY_REASONS = ("st_history_missing", "st_history_stale", "st_history_drift")

_DIGEST_COLUMNS = ("symbol", "label", "start_date", "end_date")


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


def st_history_rows_digest(frame: pl.DataFrame) -> str:
    """Canonical row digest: the four interval columns, sorted, then hashed."""
    rows = (
        frame.select(list(_DIGEST_COLUMNS))
        .with_columns(
            pl.col("start_date").cast(pl.Utf8),
            pl.col("end_date").cast(pl.Utf8),
        )
        .sort(list(_DIGEST_COLUMNS))
        .to_dicts()
    )
    return _canonical_hash(rows)


def _receipt_dir(config: Config) -> Path:
    return config.meta_root / "quality" / "coverage" / ST_HISTORY_CLAIM


def _sh_sz_universe(
    config: Config, read_context: ReadContext | None = None
) -> list[str] | None:
    """Coverage baseline: every SH/SZ code the lake's curated instruments list.

    Read straight from ``instruments`` rather than through ``steps.common``:
    ``quality`` sits below ``steps`` in the import-layer ratchet, and a coverage
    check must stay disk-only instead of falling through to a source fetch.
    ``None`` when the instrument catalog is absent or holds no SH/SZ rows after
    placeholder filtering — coverage cannot be proven, which every caller treats
    as a rejection rather than an empty baseline.
    """
    from cnequity.domain.symbols import is_subscription_placeholder
    from cnequity.storage.instrument_catalog import load_curated_instruments

    frame = load_curated_instruments(config, read_context)
    if frame is None or frame.is_empty() or "symbol" not in frame.columns:
        return None
    names = frame["name"].to_list() if "name" in frame.columns else [None] * frame.height
    symbols = frame["symbol"].to_list()
    resolved = sorted(
        {
            str(symbol)
            for name, symbol in zip(names, symbols, strict=True)
            if symbol is not None
            and str(symbol).endswith((".SH", ".SZ"))
            and not is_subscription_placeholder(name, symbol)
        }
    )
    # 目录里没有 .SH/.SZ 条目（例如只剩北交所与认购占位行）时，空基线会让
    # 覆盖校验空转：publish 签出无证明的收据、report 空泛地 verified=True。
    # 与整个 instruments 目录缺失同样处理——覆盖无法被证明即拒绝。
    return resolved or None


def _covered_symbols(frame: pl.DataFrame) -> set[str]:
    return set(frame["symbol"].drop_nulls().to_list())


def _max_confirmed_end(frame: pl.DataFrame) -> str | None:
    end = frame["end_date"].drop_nulls().max()
    return end.isoformat() if end is not None else None


def publish_st_history_receipt(
    config: Config, *, read_context: ReadContext | None = None
) -> Path:
    """Sign the curated table. Refuses when it is empty, incomplete or unstable.

    The receipt is immutable and named by the row digest, so a changed table
    simply has no signed receipt until the importer re-runs; that absence is
    what ``st_history_drift`` reports.
    """
    frame = _read_curated(config, read_context)
    if frame is None or frame.is_empty():
        raise ValueError("cannot publish st_history receipt: curated table is empty")
    missing_columns = [name for name in _DIGEST_COLUMNS if name not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"cannot publish st_history receipt: missing column(s) {missing_columns}"
        )
    rows_sha256 = st_history_rows_digest(frame)
    # 签发前再读一遍：curated 的 digest 必须与待签一致，中途被改写就拒签。
    verify = _read_curated(config, read_context)
    if verify is None or st_history_rows_digest(verify) != rows_sha256:
        raise ValueError("curated st_history changed while publishing its receipt")

    covered = _covered_symbols(frame)
    required = _sh_sz_universe(config, read_context)
    if required is None:
        raise ValueError("cannot publish st_history receipt: instruments are missing")
    missing = [symbol for symbol in required if symbol not in covered]
    if missing:
        raise ValueError(
            f"st_history is missing {len(missing)} SH/SZ instrument(s) from instruments"
        )
    if ST_HISTORY_CANARY not in covered:
        raise ValueError(f"st_history has no record for canary {ST_HISTORY_CANARY}")

    receipt = {
        "claim": ST_HISTORY_CLAIM,
        "schema_version": ST_HISTORY_SCHEMA_VERSION,
        "source": ST_HISTORY_SOURCE,
        "universe": ST_HISTORY_UNIVERSE,
        "symbols_sha256": symbol_scope_hash(sorted(covered)),
        "symbols_count": len(covered),
        "intervals_count": frame.height,
        "rows_sha256": rows_sha256,
        "max_confirmed_end": _max_confirmed_end(frame),
        "canary_symbol": ST_HISTORY_CANARY,
        "imported_at": datetime.now(timezone.utc).isoformat(),
    }
    path = _receipt_dir(config) / f"{rows_sha256}.json"
    _atomic_json(path, receipt)
    return path


def _load_receipt(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("claim") != ST_HISTORY_CLAIM:
        return None
    return payload


def _matching_receipt(config: Config, rows_sha256: str) -> dict[str, Any] | None:
    """The receipt that signs the row digest currently on disk, if any.

    Matched on the receipt's own ``rows_sha256`` rather than its filename: a
    receipt published before the digest-named convention still signs the table
    it names.
    """
    directory = _receipt_dir(config)
    candidate = directory / f"{rows_sha256}.json"
    if candidate.is_file():
        payload = _load_receipt(candidate)
        if payload is not None and payload.get("rows_sha256") == rows_sha256:
            return payload
    if directory.exists():
        for path in sorted(directory.glob("*.json")):
            payload = _load_receipt(path)
            if payload is not None and payload.get("rows_sha256") == rows_sha256:
                return payload
    return None


def _any_receipt(config: Config) -> bool:
    directory = _receipt_dir(config)
    if not directory.exists():
        return False
    return any(_load_receipt(path) for path in directory.glob("*.json"))


def _conflict_count(
    config: Config,
    frame: pl.DataFrame,
    read_context: ReadContext | None,
) -> int:
    """Rows the snapshot explicitly called normal that an interval says is ST."""
    from cnequity.storage.published import published

    status = published(config, "trading_status", read_context).scan()
    if status is None:
        return 0
    names = set(status.collect_schema().names())
    if not {"symbol", "trade_date", "risk_warning"} <= names:
        return 0
    explicit_false = (
        status.filter(
            pl.col("risk_warning").is_not_null() & (pl.col("risk_warning") == False)  # noqa: E712
        )
        .select("symbol", "trade_date")
        .unique()
    )
    intervals = frame.select("symbol", "start_date", "end_date").lazy()
    covered = (
        explicit_false.join(intervals, on="symbol", how="inner")
        .filter(pl.col("start_date") <= pl.col("trade_date"))
        .filter(pl.col("end_date").is_null() | (pl.col("trade_date") < pl.col("end_date")))
        .select("symbol", "trade_date")
        .unique()
        .select(pl.len())
        .collect()
    )
    return int(covered.item())


def _empty_report(reason: str | None) -> dict[str, Any]:
    return {
        "verified": False,
        "reason": reason,
        "symbols_count": 0,
        "intervals_count": 0,
        "conflict_count": 0,
        "receipt": None,
    }


def st_history_evidence_report(
    config: Config,
    *,
    symbols: list[str] | None = None,
    read_context: ReadContext | None = None,
) -> dict[str, Any]:
    """Whether a signed table still backs the current SH/SZ universe."""
    frame = _read_curated(config, read_context)
    if frame is None or frame.is_empty():
        return _empty_report("st_history_missing")
    rows_sha256 = st_history_rows_digest(frame)
    receipt = _matching_receipt(config, rows_sha256)
    if receipt is None:
        # 有收据但对不上当前表 = 表在签发后被改过；一份都没有 = 从未签过。
        return _empty_report("st_history_drift" if _any_receipt(config) else "st_history_missing")

    covered = _covered_symbols(frame)
    if symbols is not None:
        required: list[str] | None = list(symbols)
    else:
        required = _sh_sz_universe(config, read_context)
    stale = required is None or any(symbol not in covered for symbol in required)
    conflict_count = _conflict_count(config, frame, read_context)
    return {
        "verified": not stale,
        "reason": "st_history_stale" if stale else None,
        "symbols_count": len(covered),
        "intervals_count": frame.height,
        "conflict_count": conflict_count,
        "receipt": receipt,
    }


def apply_st_history(
    df: pl.DataFrame,
    data_root: Config | str | Path,
    *,
    read_context: ReadContext | None = None,
) -> pl.DataFrame:
    """OR interval coverage into ``risk_warning``; other columns are untouched."""
    if "symbol" not in df.columns or "trade_date" not in df.columns:
        return df
    frame = _read_curated(_config(data_root), read_context)
    if frame is None or frame.is_empty():
        return df

    out = df
    if "risk_warning" not in out.columns:
        out = out.with_columns(pl.lit(False).cast(pl.Boolean).alias("risk_warning"))
    intervals = frame.select("symbol", "start_date", "end_date")
    covered = (
        out.select("symbol", "trade_date")
        .unique()
        .join(intervals, on="symbol", how="inner")
        .filter(pl.col("start_date") <= pl.col("trade_date"))
        .filter(pl.col("end_date").is_null() | (pl.col("trade_date") < pl.col("end_date")))
        .select("symbol", "trade_date")
        .unique()
        .with_columns(pl.lit(True).alias("__st_covered"))
    )
    out = out.join(covered, on=["symbol", "trade_date"], how="left")
    return out.with_columns(
        (
            pl.col("risk_warning").fill_null(False) | pl.col("__st_covered").fill_null(False)
        ).alias("risk_warning")
    ).drop("__st_covered")
