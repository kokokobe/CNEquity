"""Receipt and report half of the ``st_history`` interval reference table.

ST intervals and the read-time merge live in ``cnequity.query.st_history``
(the query layer): a symbol is ST on ``D`` when one of its [left-closed,
right-open) ranges covers ``D``. Coverage is proven once, per table, by a
receipt that names the symbol set and hashes the row set — it does not expire
when the calendar advances, only when the universe or the table changes.

This module signs that receipt and reports whether it still backs the current
universe. It re-exports the read-path names (``apply_st_history``,
``read_st_history``, ``st_history_rows_digest``) so callers that historically
imported them from here keep working; the query exit imports them from the
sibling module directly.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from cnequity.config import Config
from cnequity.meta_layout import SOURCE_CACHE
from cnequity.quality.st_coverage import _atomic_json, symbol_scope_hash
from cnequity.query.st_history import ST_HISTORY_DIGEST_COLUMNS
from cnequity.query.st_history import apply_st_history as apply_st_history
from cnequity.query.st_history import read_st_history as read_st_history
from cnequity.query.st_history import st_history_rows_digest as st_history_rows_digest
from cnequity.storage.read_context import ReadContext

ST_HISTORY_CLAIM = "st_history"
ST_HISTORY_SCHEMA_VERSION = 1
ST_HISTORY_SOURCE = "qmt"
ST_HISTORY_UNIVERSE = "all_a_sh_sz"
#: 沿用适配器已钉死的 canary：该标的必然有 ST 历史，空返回即终端的 ST 数据未下载。
ST_HISTORY_CANARY = "000004.SZ"
ST_HISTORY_REASONS = ("st_history_missing", "st_history_stale", "st_history_drift")

#: 每次导入实际查询过的代码集，按 run_id 落盘供 compact 钩子与重签读取。
#: 收据只承载它，而不是"表内有行的代码"——从未 ST 的标的合法地没有行。
ST_HISTORY_CHECKED_DIR = SOURCE_CACHE / "st_history_checked"
_ST_HISTORY_CHECKED_KEEP = 5

#: How many conflict-count answers to keep; a miss costs one full status scan.
_CONFLICT_COUNT_CACHE_LIMIT = 8
_conflict_count_cache: dict[tuple[str, str, str, tuple[str, ...] | None], int] = {}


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


def st_history_checked_path(config: Config, run_id: str) -> Path:
    """Where the import run records the symbol set it actually queried."""
    return config.meta_root / ST_HISTORY_CHECKED_DIR / f"{run_id}.json"


def record_checked_symbols(
    config: Config, run_id: str, symbols: list[str]
) -> Path:
    """Persist one run's queried symbol set; keeps only the newest few records.

    ``run_id`` is unique, so this file is never a re-derived baseline: it is
    the import's own input scope, written in the same process that queried it.
    """
    checked = sorted({str(symbol) for symbol in symbols})
    path = st_history_checked_path(config, run_id)
    _atomic_json(
        path,
        {
            "run_id": run_id,
            "checked_symbols": checked,
            "checked_symbols_count": len(checked),
        },
    )
    _prune_checked_records(path.parent)
    return path


def read_checked_symbols(config: Config, run_id: str) -> list[str] | None:
    """The queried symbol set recorded for *run_id*, ``None`` when absent."""
    path = st_history_checked_path(config, run_id)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    values = payload.get("checked_symbols")
    if not isinstance(values, list):
        return None
    return [str(value) for value in values]


def _prune_checked_records(directory: Path) -> None:
    files = [path for path in directory.glob("*.json") if path.is_file()]
    if len(files) <= _ST_HISTORY_CHECKED_KEEP:
        return
    files.sort(key=lambda path: (path.stat().st_mtime_ns, path.name))
    for stale in files[: len(files) - _ST_HISTORY_CHECKED_KEEP]:
        try:
            stale.unlink()
        except OSError:
            pass


def _prior_checked_symbols(config: Config, rows_sha256: str) -> list[str] | None:
    """Checked set of the receipt signing this table, else the newest one.

    Used by the re-sign path when the caller lacks the import's run record: a
    receipt printed by the checked-set-aware importer carries the queried set,
    so re-signing keeps detecting new listings without a re-import.
    """
    directory = _receipt_dir(config)
    if not directory.exists():
        return None
    candidates: list[dict[str, Any]] = []
    for path in directory.glob("*.json"):
        payload = _load_receipt(path)
        if payload is None:
            continue
        values = payload.get("checked_symbols")
        if isinstance(values, list) and values:
            candidates.append(payload)
    if not candidates:
        return None
    for payload in candidates:
        if payload.get("rows_sha256") == rows_sha256:
            return sorted({str(value) for value in payload["checked_symbols"]})
    newest = max(candidates, key=lambda payload: str(payload.get("imported_at") or ""))
    return sorted({str(value) for value in newest["checked_symbols"]})


def publish_st_history_receipt(
    config: Config,
    *,
    checked_symbols: list[str] | None = None,
    read_context: ReadContext | None = None,
) -> Path:
    """Sign the curated table. Refuses when it is empty, incomplete or unstable.

    *checked_symbols* is the symbol set the import actually queried — symbols
    that answered "never ST" are checked, not missing, and never need a row.
    With it the receipt certifies ``checked ⊇ instruments`` (a short answer is
    the new-listing/stale signal) and ``table rows ⊆ checked`` (no rogue row).
    Without it (re-sign) the set is reused from a prior receipt so the gate
    keeps detecting growth; only a lake with no checked-set receipt at all
    falls back to the table's own symbols.

    The receipt is immutable and named by the row digest, so a changed table
    simply has no signed receipt until the importer re-runs; that absence is
    what ``st_history_drift`` reports.
    """
    frame = read_st_history(config, read_context=read_context)
    if frame is None or frame.is_empty():
        raise ValueError("cannot publish st_history receipt: curated table is empty")
    missing_columns = [
        name for name in ST_HISTORY_DIGEST_COLUMNS if name not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            f"cannot publish st_history receipt: missing column(s) {missing_columns}"
        )
    rows_sha256 = st_history_rows_digest(frame)
    # 签发前再读一遍：curated 的 digest 必须与待签一致，中途被改写就拒签。
    verify = read_st_history(config, read_context=read_context)
    if verify is None or st_history_rows_digest(verify) != rows_sha256:
        raise ValueError("curated st_history changed while publishing its receipt")

    covered = _covered_symbols(frame)
    required = _sh_sz_universe(config, read_context)
    if required is None:
        raise ValueError("cannot publish st_history receipt: instruments are missing")
    if checked_symbols is not None:
        checked = sorted({str(symbol) for symbol in checked_symbols})
    else:
        checked = _prior_checked_symbols(config, rows_sha256)
        if checked is None:
            # 旧收据没有 checked 清单：只能按表内有行的代码兜底（历史行为）。
            checked = sorted(covered)
    checked_set = set(checked)

    missing = [symbol for symbol in required if symbol not in checked_set]
    if missing:
        raise ValueError(
            f"st_history is missing {len(missing)} SH/SZ instrument(s) from instruments"
        )
    rogue = sorted(covered - checked_set)
    if rogue:
        raise ValueError(
            f"st_history has {len(rogue)} row symbol(s) outside the checked symbol set"
        )
    if ST_HISTORY_CANARY not in covered:
        raise ValueError(f"st_history has no record for canary {ST_HISTORY_CANARY}")

    receipt = {
        "claim": ST_HISTORY_CLAIM,
        "schema_version": ST_HISTORY_SCHEMA_VERSION,
        "source": ST_HISTORY_SOURCE,
        "universe": ST_HISTORY_UNIVERSE,
        "symbols_sha256": symbol_scope_hash(checked),
        "symbols_count": len(checked),
        "checked_symbols": checked,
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
    *,
    symbols: list[str] | None = None,
) -> int:
    """Rows the snapshot explicitly called normal that an interval says is ST.

    The join used to scan the whole ``trading_status`` table on every gate
    call. It is now restricted to *symbols* when the caller has them (the qmt
    branch always passes the SH/SZ subset), and the answer is cached on the
    published table's identity, the interval row digest and that symbol set —
    a cache hit costs no scan, a miss costs one per process per table state.
    """
    from cnequity.storage.published import published

    status = published(config, "trading_status", read_context)
    status_scan = status.scan()
    if status_scan is None:
        return 0
    names = set(status_scan.collect_schema().names())
    if not {"symbol", "trade_date", "risk_warning"} <= names:
        return 0

    symbol_key = None if symbols is None else tuple(sorted(set(symbols)))
    cache_key = (
        str(status.root),
        status.identity(),
        st_history_rows_digest(frame),
        symbol_key,
    )
    cached = _conflict_count_cache.get(cache_key)
    if cached is not None:
        return cached

    explicit_false = (
        status_scan.filter(
            pl.col("risk_warning").is_not_null() & (pl.col("risk_warning") == False)  # noqa: E712
        )
        .select("symbol", "trade_date")
        .unique()
    )
    if symbol_key is not None:
        explicit_false = explicit_false.filter(pl.col("symbol").is_in(list(symbol_key)))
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
    count = int(covered.item())
    if len(_conflict_count_cache) >= _CONFLICT_COUNT_CACHE_LIMIT:
        _conflict_count_cache.clear()
    _conflict_count_cache[cache_key] = count
    return count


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
    frame = read_st_history(config, read_context=read_context)
    if frame is None or frame.is_empty():
        return _empty_report("st_history_missing")
    rows_sha256 = st_history_rows_digest(frame)
    receipt = _matching_receipt(config, rows_sha256)
    if receipt is None:
        # 有收据但对不上当前表 = 表在签发后被改过；一份都没有 = 从未签过。
        return _empty_report("st_history_drift" if _any_receipt(config) else "st_history_missing")

    covered = _covered_symbols(frame)
    # 收据 certify 的是"导入实际查询过的代码集"；退市让基线缩小不算 stale，
    # 新股不在清单里才算。旧收据没有该字段时退回表内代码（历史语义）。
    receipt_checked = receipt.get("checked_symbols")
    if isinstance(receipt_checked, list) and receipt_checked:
        checked = {str(symbol) for symbol in receipt_checked}
    else:
        checked = covered
    if covered - checked:
        # 表里有代码超出收据的已查询集合：收据与表不再互相背书，按 drift 处理。
        return _empty_report("st_history_drift")
    if symbols is not None:
        required: list[str] | None = list(symbols)
    else:
        required = _sh_sz_universe(config, read_context)
    stale = required is None or any(symbol not in checked for symbol in required)
    conflict_count = _conflict_count(config, frame, read_context, symbols=symbols)
    return {
        "verified": not stale,
        "reason": "st_history_stale" if stale else None,
        "symbols_count": len(covered),
        "intervals_count": frame.height,
        "conflict_count": conflict_count,
        "receipt": receipt,
    }
