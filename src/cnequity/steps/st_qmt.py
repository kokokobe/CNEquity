"""Stage historical ST rows from the local QMT terminal (``source=qmt``).

The adapter (``cnequity.adapters.qmt_st``) owns the range semantics; this step
only decides scope/window, stages rows and reports per-symbol evidence counts
so the checkpoint/receipt can be written by ``cnequity.quality.st_coverage``.

Deliberately NOT wired into ``trading_status``: that step already merges three
vendors, and a fourth source with different evidence semantics belongs in its
own step so a qmt failure cannot masquerade as a vendor outage.
"""

from __future__ import annotations

import logging
from datetime import date

import polars as pl

from cnequity.adapters.qmt_st import ST_QMT_SOURCE, QmtStSourceError, fetch_st_rows
from cnequity.domain.schemas import with_provenance
from cnequity.orchestrator.registry import register_step
from cnequity.run_scope import backfill_of
from cnequity.steps.common import list_trading_dates, load_symbols
from cnequity.storage.parquet import StagingWriter

_SH_SZ_SUFFIXES = (".SH", ".SZ")

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)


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


def _traded_keys(config, symbols: list[str], start: date, end: date) -> set[tuple[str, date]]:
    """窗口内真实有成交的 ``(symbol, trade_date)``；停牌日不在其中。

    ST 源只回答"是不是风险警示"，对"当天有没有停牌"没有发言权。若对停牌日
    也写 ``status=normal``，主键碰撞时会靠更晚的 ``fetched_at`` 压掉 baostock
    的真实 ``suspended`` —— ``qmt`` 未登记在 ``trading_status.evidence_rank``
    的任何集合里，默认落 ``EVIDENCE_POINT_IN_TIME``，与 baostock 同级。

    口径与 ``cne_production.read_universe`` 一致：``volume > 0`` 才算有成交。
    """
    from cnequity.query.parquet_scan import dataset_has_parquet, scan_parquet_root

    root = config.curated_root / "daily_bars"
    if not dataset_has_parquet(root):
        return set()
    # daily_bars 当前是月分区（trade_date=2026-11）：按日分区裁剪会报
    # DateYMD 解析失败，扫全历史又太慢。只读窗口覆盖的月份，秒级完成。
    months = sorted({f"{start:%Y-%m}", f"{end:%Y-%m}"})
    frames = []
    for month in months:
        part = root / f"trade_date={month}"
        if not part.is_dir():
            continue
        files = [str(f).replace("\\", "/") for f in sorted(part.glob("*.parquet"))]
        if not files:
            continue
        frames.append(
            pl.scan_parquet(files)
            .filter(
                pl.col("trade_date").is_between(start, end)
                & pl.col("symbol").is_in(symbols)
                & (pl.col("volume") > 0)
            )
            .select("symbol", "trade_date")
            .collect()
        )
    if not frames:
        return set()
    frame = pl.concat(frames)
    return set(zip(frame["symbol"].to_list(), frame["trade_date"].to_list()))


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

    frame = pl.DataFrame(rows)

    # `status` 由"当日是否有成交"决定，不是 ST 接口的结论——ST 接口只回答
    # risk_warning。停在 normal 会在主键碰撞时靠更晚的 fetched_at 压掉
    # baostock 的真实 suspended（qmt 未登记证据等级，默认与 baostock 同级）。
    traded = _traded_keys(config, symbols, start, end)
    suspended = 0
    if traded:
        keys = pl.DataFrame(
            {
                "symbol": [symbol for symbol, _ in traded],
                "trade_date": [day for _, day in traded],
            },
            schema={
                "symbol": frame.schema["symbol"],
                "trade_date": frame.schema["trade_date"],
            },
        ).with_columns(pl.lit(True).alias("_traded"))
        frame = frame.join(keys, on=["symbol", "trade_date"], how="left").with_columns(
            pl.col("_traded").fill_null(False)
        )
        suspended = int(frame.select((~pl.col("_traded")).sum()).item())
        frame = frame.with_columns(
            pl.when(pl.col("_traded")).then(pl.col("status"))
            .otherwise(pl.lit("suspended")).alias("status"),
            pl.when(pl.col("_traded")).then(pl.col("is_trading"))
            .otherwise(pl.lit(False)).alias("is_trading"),
        ).drop("_traded")
        if suspended:
            logger.info(
                "st_qmt: %d 个格子无成交，按停牌写入（ST 只定 risk_warning）",
                suspended,
            )

    frame = with_provenance(frame, source=ST_QMT_SOURCE, data_version="v1")
    StagingWriter(config.staging_root).write_batch(
        "trading_status", run_id, f"qmt-{trade_date.strftime('%Y%m%d')}", frame)
    return {
        "rows_written": frame.height,
        "status": "warning" if failures else "success",
        "evidence_rows_by_symbol": counts,
        "suspended_no_bar_keys": suspended,
        "unresolved": failures,
        "window": [start.isoformat(), end.isoformat()],
    }
