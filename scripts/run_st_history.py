#!/usr/bin/env python
"""导入 QMT 历史 ST/*ST 区间表到 `st_history`（区间表导入 + 表级收据）。

区间语义由适配器 `cnequity.adapters.qmt_st` 负责；本脚本只跑 `st_history`
单步作业（含 compact），成功后由 `publish_st_history_receipt` 签发表级收据。
区间表是**全历史快照**：一次导入覆盖整个区间表，`--start` / `--end` 仅为
保留调用兼容而解析，但会被忽略。`--enable-qmt` 只在本次进程内打开
`sources['qmt']`，不改配置文件。

签发收据失败（`ValueError`）时打印 `{"st_receipt_error": ...}` 并以非零
退出：导入本身可能已成功，错误文本告诉操作者认证为何失败。

用法：
    py -3.14 scripts/run_st_history.py --config ../qplatform/configs/cnequity.toml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cnequity.cli._shared import resolve_config_path  # noqa: E402
from cnequity.config import load_config  # noqa: E402
from cnequity.domain.market_time import shanghai_today  # noqa: E402
from cnequity.orchestrator.engine import JobEngine  # noqa: E402
from cnequity.quality.st_history import publish_st_history_receipt  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import the QMT ST interval table into st_history"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--start",
        help="保留调用兼容；区间表是全历史导入，此参数被忽略",
    )
    parser.add_argument(
        "--end",
        help="保留调用兼容；区间表是全历史导入，此参数被忽略",
    )
    parser.add_argument(
        "--enable-qmt",
        action="store_true",
        help="本次进程内打开 sources['qmt']（不改配置文件）",
    )
    args = parser.parse_args(argv)

    cfg = load_config(resolve_config_path(args.config))
    if args.enable_qmt:
        cfg.sources["qmt"] = True

    result = dict(
        JobEngine(cfg).run_job(
            "st_history",
            trade_date=shanghai_today(),
            steps=["st_history", "compact"],
            backfill=True,
        )
    )
    # 收据必须认证本次导入实际查询过的代码集（从未 ST 的标的空返回也算已查询）。
    checked_symbols = None
    for row in result.get("results") or []:
        if row.get("step") == "st_history" and "checked_symbols" in row:
            checked_symbols = row["checked_symbols"]
            break
    sign_kwargs = {}
    if checked_symbols is not None:
        sign_kwargs["checked_symbols"] = checked_symbols
    try:
        receipt = publish_st_history_receipt(cfg, **sign_kwargs)
    except ValueError as exc:
        print(json.dumps({"st_receipt_error": str(exc)}, ensure_ascii=False))
        return 1
    result["st_receipt"] = str(receipt)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    status = str(result.get("status") or "")
    return 0 if status in {"success", "warning"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
