"""回收 staging 残留 —— 只是 ``cne run reclaim`` 的一个可读外壳。

真正的判据在 ``cnequity.storage.staging_reclaim``，后台「丢弃可回收的 staging」用的
也是同一份代码。这里保留脚本形态有两个用处：dry-run 打人类可读的摘要，而不是给面板
消费的 JSON；以及湖上的老脚本可以直接调它。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cnequity.cli._shared import _cfg  # noqa: E402
from cnequity.storage import staging_reclaim  # noqa: E402


def _summary(title: str, runs) -> None:
    if not runs:
        print(f"{title}: 0")
        return
    print(f"{title}: {len(runs)} runs / {sum(r.files for r in runs)} files / "
          f"{sum(r.bytes for r in runs) / 1e6:.1f} MB")
    for name, count in Counter(r.dataset for r in runs).most_common(6):
        print(f"    {name:24s} {count}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", choices=("all", "compacted", "failed"), default="all")
    ap.add_argument("--apply", action="store_true", help="真的移动（默认只预览）")
    ap.add_argument("--time-budget", type=float, default=300.0,
                    help="核对失败批次覆盖率的时间上限（秒）")
    args = ap.parse_args()

    cfg = _cfg(args.config)
    plan = staging_reclaim.plan(cfg, kind=args.kind, time_budget=args.time_budget)
    print(f"staging: {cfg.staging_root}")
    _summary("可回收（已 compact、无占用）", plan.compacted)
    _summary("可回收（未完成批次，但键已被湖覆盖）", plan.failed)
    if plan.skipped:
        print("跳过：", dict(Counter(i["reason"] for i in plan.skipped)))
    if plan.kept:
        print("保留：", dict(Counter(i["reason"] for i in plan.kept)))
        for item in plan.kept:
            if item["reason"] == "lake_missing_keys":
                print(f"    {item['dataset']} {item['run_id'][:12]}… "
                      f"湖缺 {item['missing_keys']} 条键")

    selected = plan.selected(args.kind)
    if not args.apply:
        print(f"\n[dry-run] 共 {len(selected)} 个 run 可回收；加 --apply 执行")
        return 0
    if not selected:
        print("\n没有可回收的批次")
        return 0
    result = staging_reclaim.apply(cfg, selected, tag=args.kind)
    print(f"\n已移动 {result['moved']} runs / {result['files']} files / "
          f"{result['reclaimed_bytes'] / 1e6:.1f} MB")
    print(f"回收站 {result['trash']}\n清单   {result['journal']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
