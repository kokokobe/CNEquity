"""Stage historical ST rows from the local QMT terminal (``source=qmt``).

The adapter (``cnequity.adapters.qmt_st``) owns the range semantics; this step
only decides scope/window, stages rows and reports per-symbol evidence counts
so the checkpoint/receipt can be written by ``cnequity.quality.st_coverage``.

Deliberately NOT wired into ``trading_status``: that step already merges three
vendors, and a fourth source with different evidence semantics belongs in its
own step so a qmt failure cannot masquerade as a vendor outage.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from cnequity.adapters.qmt_st import ST_QMT_SOURCE, QmtStSourceError, fetch_st_rows
from cnequity.domain.schemas import with_provenance
from cnequity.orchestrator.registry import register_step
from cnequity.run_scope import backfill_of
from cnequity.steps.common import list_trading_dates, load_symbols
from cnequity.storage.parquet import StagingWriter

_SH_SZ_SUFFIXES = (".SH", ".SZ")


def _window(config, trade_date: date) -> tuple[date, date]:
    window = backfill_of(config)
    if window.active and window.start and window.end:
        return window.start, window.end
    return trade_date, trade_date


def _scope_symbols(config, trade_date: date) -> list[str]:
    window = backfill_of(config)
    if window.active and window.symbols:
        return [s for s in window.symbols if s.endswith(_SH_SZ_SUFFIXES)]
    return [s for s in load_symbols(config) if s.endswith(_SH_SZ_SUFFIXES)]


@register_step("st_qmt", group="core", requires_workers=False,
               input_datasets=("instruments",), outputs=("trading_status",))
def step_st_qmt(config, trade_date: date, run_id: str, context: dict) -> dict:
    if not config.sources.get("qmt", False):
        return {"rows_written": 0, "status": "skipped",
                "reason": "qmt ST source disabled"}

    start, end = _window(config, trade_date)
    days = list_trading_dates(config, start, end)
    if not days:
        return {"rows_written": 0, "status": "skipped",
                "reason": "no trading days in requested window"}

    symbols = _scope_symbols(config, trade_date)
    if not symbols:
        return {"rows_written": 0, "status": "skipped",
                "reason": "no SH/SZ symbols in scope"}

    try:
        rows, counts, failures = fetch_st_rows(
            config, symbols, start=start, end=end,
            trading_days=days,
        )
    except QmtStSourceError as exc:
        # 终端没下载 ST 数据：这是源不可用，不是"全市场从未 ST"。
        return {"rows_written": 0, "status": "failed",
                "reason": str(exc), "error_code": "QMT_ST_SOURCE_UNAVAILABLE"}

    if not rows:
        return {"rows_written": 0, "status": "failed",
                "reason": "no ST evidence rows produced",
                "error_code": "QMT_ST_EVIDENCE_EMPTY"}

    frame = with_provenance(pl.DataFrame(rows), source=ST_QMT_SOURCE,
                            data_version="v1")
    StagingWriter(config.staging_root).write_batch(
        "trading_status", run_id, f"qmt-{trade_date.strftime('%Y%m%d')}", frame)
    return {
        "rows_written": frame.height,
        "status": "warning" if failures else "success",
        "evidence_rows_by_symbol": counts,
        "unresolved": failures,
        "window": [start.isoformat(), end.isoformat()],
    }
