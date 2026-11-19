#!/usr/bin/env python
#encoding:utf-8
"""只跑 `st_qmt` 步骤：把 QMT 历史 ST 区间落进 trading_status（source=qmt）。

用法：
    py -3.14 scripts/run_st_qmt.py --config ../qplatform/configs/cnequity.toml \
        --start 2026-11-17 --end 2026-11-17 --symbols 600000.SH --enable-qmt

`--enable-qmt` 只在本次进程里打开 `sources['qmt']`，不改配置文件；切换主源是
单独的一次显式决定（见 plans/2026-11-19-qmt-st-source-integration.md Task 4）。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cnequity.cli._shared import resolve_config_path  # noqa: E402
from cnequity.config import load_config  # noqa: E402
from cnequity.orchestrator.engine import JobEngine  # noqa: E402
from cnequity.quality.st_coverage import (  # noqa: E402
    QMT_ST_SOURCE,
    build_st_scope,
    current_st_universe,
    publish_st_coverage_receipt,
    write_st_checkpoint,
)
from cnequity.run_scope import set_backfill  # noqa: E402


def _day(value: str) -> date:
    return date.fromisoformat(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the st_qmt step only")
    parser.add_argument("--config", required=True)
    parser.add_argument("--start", required=True, help="窗口起始日 YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="窗口结束日 YYYY-MM-DD")
    parser.add_argument("--symbols", default="", help="逗号分隔；留空=沪深全量")
    parser.add_argument("--enable-qmt", action="store_true",
                        help="本次进程内打开 sources['qmt']（不改配置文件）")
    parser.add_argument("--set-primary-qmt", action="store_true",
                        help="把湖内 ST 源标记切到 qmt（读端即可见）")
    parser.add_argument("--publish-receipt", action="store_true",
                        help="行落库后写 checkpoint 并签发 qmt ST 收据")
    args = parser.parse_args(argv)

    cfg = load_config(resolve_config_path(args.config))
    if args.set_primary_qmt:
        marker = cfg.meta_root / "state" / "st_sources.json"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"qmt": True}, ensure_ascii=False), encoding="utf-8")
        print(f"st source marker -> qmt: {marker}")
    if args.enable_qmt:
        cfg.sources["qmt"] = True
    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip()) or None
    start, end = _day(args.start), _day(args.end)
    set_backfill(cfg, active=True, start=start, end=end, symbols=symbols)

    result = JobEngine(cfg).run_job("st_qmt", trade_date=end,
                                    steps=["st_qmt", "compact"],
                                    backfill=True)
    if args.publish_receipt:
        receipt = _publish(cfg, result, start, end)
        result = dict(result)
        result["st_receipt"] = str(receipt)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    status = str(result.get("status") or "")
    return 0 if status in {"success", "warning"} else 1


def _step_output(result: dict) -> dict:
    for step in result.get("results") or ():
        if step.get("step") == "st_qmt":
            return step
    raise SystemExit("st_qmt step result not found in job output")


def _publish(cfg, result: dict, start: date, end: date) -> Path:
    """按本次取数的证据签发收据；证据来自 fetch 而非库里回读。"""
    step = _step_output(result)
    evidence = {k: int(v) for k, v in (step.get("evidence_rows_by_symbol") or {}).items()}
    if not evidence:
        raise SystemExit("st_qmt produced no evidence rows; nothing to certify")
    unresolved = [str(item) for item in (step.get("unresolved") or ())]
    # 收据的 scope 必须与闸门读数同源：current_st_universe 已按窗口内是否有 bar
    # 过滤掉退市/无成交标的，取数里多出来的那些不属于 evidence。
    scope_symbols = current_st_universe(cfg, start=start, end=end, universe="all_a_sh_sz")
    in_scope = set(scope_symbols)
    evidence = {k: v for k, v in evidence.items() if k in in_scope}
    absent = sorted(in_scope - set(evidence))
    if absent:
        raise SystemExit(f"{len(absent)} scope symbol(s) lack qmt rows: {absent[:5]}")
    scope = build_st_scope(scope_symbols, start, end,
                           universe="all_a_sh_sz", source=QMT_ST_SOURCE)
    checkpoint = {
        "schema_version": 2,
        "scope": scope,
        "status": "complete" if not unresolved else "incomplete",
        "completed_symbols": sorted(evidence),
        "unresolved_symbols": unresolved,
        "evidence_rows_by_symbol": evidence,
        "completion_run_id": result.get("run_id"),
    }
    write_st_checkpoint(cfg, checkpoint)
    return publish_st_coverage_receipt(cfg, checkpoint)


if __name__ == "__main__":
    raise SystemExit(main())
