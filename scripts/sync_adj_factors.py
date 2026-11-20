# encoding: utf-8
"""对指定标的补齐复权因子（走湖侧正规 derive 流程，写 manifest）。

背景：`daily_bars` 回填后，`adj_factors` 不会自动覆盖"新股上市初期"的会话
（日志原文：Adjusted prices follow once adj_factors covers these sessions）。
qplatform 侧读 hfq 日线时发现 factor 为空即 `ADJUSTMENT_EXACTNESS_REQUIRED`。

本脚本直接复用 `cnequity.cli.backfill_cmds._sync_adj_factors`——与
`cne backfill daily_bars` 事后同步是同一段代码，带 `_published_derive`
的发布记录，不手写任何因子值。

用法：
    cd D:/quantitative_qmt/CNEquity
    py -3.14 scripts/sync_adj_factors.py --config ../qplatform/configs/cnequity.toml \
        --symbols 001381.SZ,688827.SH
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--symbols", required=True, help="逗号分隔")
    parser.add_argument("--no-realign", action="store_true",
                        help="缺省 realign（保留已算因子，只补缺的会话）")
    args = parser.parse_args()

    from cnequity.cli._shared import _cfg
    from cnequity.cli.backfill_cmds import _sync_adj_factors

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    cfg = _cfg(args.config)
    print(f"config: {args.config}", file=sys.stderr)
    print(f"symbols: {symbols} | realign={not args.no_realign}", file=sys.stderr)

    result = _sync_adj_factors(
        cfg, symbols,
        realign=not args.no_realign,
        input_label="manual sync",
        rerun="cne run daily",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
