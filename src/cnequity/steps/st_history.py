"""Import the raw QMT ST/*ST interval table into ``st_history`` (``source=qmt``).

区间语义（左闭右开、``20380119`` 哨兵归一 NULL）由适配器
``cnequity.adapters.qmt_st.fetch_st_intervals`` 负责；本步骤只决定范围、
落 staging，并报告区间数与代码数。

Deliberately NOT wired into ``trading_status``：逐日 ``risk_warning`` 由
``cnequity.query.st_history.apply_st_history`` 在读取时合并，本步骤不再写
逐日行。表级证据收据（``publish_st_history_receipt``）由 compact 的
after_commit 钩子在提交后签发（``scripts/run_st_history.py`` 也会显式
重签一次），不在步骤内。
"""

from __future__ import annotations

from datetime import date

from cnequity.adapters.qmt_st import ST_QMT_SOURCE, QmtStSourceError, fetch_st_intervals
from cnequity.domain.schemas import with_provenance
from cnequity.orchestrator.registry import register_step
from cnequity.steps.common import load_symbols
from cnequity.storage.parquet import StagingWriter

_SH_SZ_SUFFIXES = (".SH", ".SZ")


@register_step(
    "st_history",
    group="core",
    requires_workers=False,
    input_datasets=("instruments",),
    outputs=("st_history",),
)
def step_st_history(config, trade_date: date, run_id: str, context: dict) -> dict:
    if not config.sources.get("qmt", False):
        return {
            "rows_written": 0,
            "status": "skipped",
            "reason": "qmt ST source disabled",
            "checked_symbols": [],
            "checked_symbols_count": 0,
        }

    # 覆盖面基准与收据校验同源：instruments 里 .SH/.SZ 结尾的全集。
    symbols = [s for s in load_symbols(config) if s.endswith(_SH_SZ_SUFFIXES)]
    if not symbols:
        return {
            "rows_written": 0,
            "status": "skipped",
            "reason": "no SH/SZ symbols in scope",
            "checked_symbols": [],
            "checked_symbols_count": 0,
        }

    try:
        frame = fetch_st_intervals(config, symbols)
    except QmtStSourceError as exc:
        # 终端没下载 ST 数据：这是源不可用，不是"全市场从未 ST"。
        return {
            "rows_written": 0,
            "status": "failed",
            "reason": str(exc),
            "error_code": "QMT_ST_SOURCE_UNAVAILABLE",
            "checked_symbols": [],
            "checked_symbols_count": 0,
        }

    if frame.is_empty():
        return {
            "rows_written": 0,
            "status": "failed",
            "reason": "no ST evidence rows produced",
            "error_code": "QMT_ST_EVIDENCE_EMPTY",
            "checked_symbols": [],
            "checked_symbols_count": 0,
        }

    frame = with_provenance(frame, source=ST_QMT_SOURCE, data_version="v1")
    StagingWriter(config.staging_root).write_batch(
        "st_history", run_id, f"import-{trade_date:%Y%m%d}", frame
    )
    # fetch_st_intervals 对终端错误直接抛错，不逐 symbol 隔离，因此到此没有
    # 未解决条目；字段保留是步骤契约。实际查询集 = 本步输入域（已过滤沪深），
    # "从未 ST" 的标的空返回也算已查询，不得由收据另行推导。
    checked_symbols = sorted(set(symbols))
    if getattr(config, "meta_root", None) is not None:
        from cnequity.quality.st_history import record_checked_symbols

        record_checked_symbols(config, run_id, checked_symbols)
    unresolved: list[str] = []
    return {
        "rows_written": frame.height,
        "status": "warning" if unresolved else "success",
        "intervals_count": frame.height,
        "symbols_count": frame["symbol"].n_unique(),
        "unresolved": unresolved,
        "receipt_published": False,
        "checked_symbols": checked_symbols,
        "checked_symbols_count": len(checked_symbols),
    }
