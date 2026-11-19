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
    args = parser.parse_args(argv)

    cfg = load_config(resolve_config_path(args.config))
    if args.enable_qmt:
        cfg.sources["qmt"] = True
    symbols = tuple(s.strip() for s in args.symbols.split(",") if s.strip()) or None
    start, end = _day(args.start), _day(args.end)
    set_backfill(cfg, active=True, start=start, end=end, symbols=symbols)

    result = JobEngine(cfg).run_job("st_qmt", trade_date=end,
                                    steps=["st_qmt", "compact"],
                                    backfill=True)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    status = str(result.get("status") or "")
    return 0 if status in {"success", "warning"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
