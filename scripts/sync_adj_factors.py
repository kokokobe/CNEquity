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
    parser.add_argument("--symbols", default=None,
                        help="逗号分隔；省略时走增量模式（不抓网络）")
    parser.add_argument("--incremental", action="store_true",
                        help="只跑 append-only 增量：补 watermark 当天缺因子"
                             "的标的（_bars_missing_factor_partition），不 refetch")
    parser.add_argument("--no-realign", action="store_true",
                        help="缺省 realign（保留已算因子，只补缺的会话）")
    args = parser.parse_args()

    from cnequity.cli._shared import _cfg
    from cnequity.cli.backfill_cmds import _sync_adj_factors

    cfg = _cfg(args.config)
    if args.incremental or not args.symbols:
        from cnequity.derive.adj_factors import compute_adj_factors
        from cnequity.cli.maintain_cmds import _published_derive

        print(f"config: {args.config}", file=sys.stderr)
        print("mode: incremental（append-only，补 watermark 当天缺因子的标的）", file=sys.stderr)
        with _published_derive(cfg, "adj_factors") as outcome:
            derived = compute_adj_factors(cfg)
            outcome["rows_written"] = derived.rows
            if derived.failed:
                outcome["status"] = "degraded"
        print(json.dumps({"rows": derived.rows, "failed": list(derived.failed)[:5]},
                         ensure_ascii=False, indent=2, default=str))
        return 0

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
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
