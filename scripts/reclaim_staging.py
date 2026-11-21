"""回收 staging 残留，给"卡在中间的批次"一个出口。

湖侧两个命令都碰不到这里：

- ``cne run clean`` 只删 *已 compact* 的批次（``run_ready_for_staging_cleanup``）；
- ``cne run compact`` 只处理 *批次已完成* 的作业，未完成的留给 ``cne run retry``。

失败/被杀的作业留下的半截批次两个条件都不满足，于是永久占着 staging。本脚本按
两类分别处理：

``--kind compacted``
    已 compact、未被占用、未被 hold 的批次，即 ``cne run clean`` 第二个问题要删的
    那批。判据直接复用 ``_staging_in_use_reason``，与湖侧完全同源。

``--kind failed``
    未完成批次的作业。这类可能含唯一副本（例如某次历史回填抓到一半），不按状态
    删，而按 *业务键是否已被 curated 覆盖* 判：该 run 的每一条 ``(symbol,
    trade_date)`` 都已在 curated 里，删除才不丢信息；只要有一条找不到，整个 run
    保留并列出。

两种模式都只做 **移动**：把 ``staging/<dataset>/run_id=<id>`` 移到
``meta/staging_reclaim/<时间戳>/`` 下，并写 journal。移动是同卷 rename，瞬间完成、
可原样搬回；确认无碍后再整体删除即可。默认 dry-run，``--apply`` 才动手。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402
import psutil  # noqa: E402

from cnequity.cli._shared import _cfg  # noqa: E402
from cnequity.domain.datasets import DATASETS  # noqa: E402
from cnequity.file_lock import is_locked  # noqa: E402
from cnequity.storage.lifecycle.resources import resource_holds  # noqa: E402

# (symbol, trade_date) 是这些数据集的主键，用它比对就等价于整行比对。
BAR_LIKE = {
    "daily_bars",
    "index_bars",
    "sector_bars",
    "trading_status",
    "valuation_metrics",
    "adj_factors",
    "margin_trading",
    "northbound_holdings",
    "fund_flow",
    "sector_fund_flow",
    "market_breadth",
}


def _iter_staging_runs(staging_root: Path):
    for dataset_dir in sorted(staging_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        for run_dir in sorted(dataset_dir.glob("run_id=*")):
            files = list(run_dir.glob("*.parquet"))
            if files:
                yield dataset_dir.name, run_dir.name.split("=", 1)[1], run_dir, files


def _size(paths) -> int:
    return sum(p.stat().st_size for p in paths if p.exists())


def _curated_root(cfg, dataset: str) -> Path:
    spec = DATASETS.get(dataset)
    layer = getattr(spec, "layer", "curated") if spec else "curated"
    root = cfg.derived_root if layer == "derived" else cfg.curated_root
    return Path(root) / dataset


def _bulk_state(cfg) -> dict[str, dict]:
    """所有 run 的状态、未完成批次数、是否有成功 compact 批，三条聚合查询取回。

    湖侧逐 run 调 ``incomplete_batch_count`` / ``_has_successful_step``，每次开一次
    连接，五百多个批次下要跑好几分钟。
    """
    con = sqlite3.connect(f"file:{Path(cfg.manifest_path).as_posix()}?mode=ro", uri=True)
    try:
        state = {rid: {"status": status, "incomplete": 0, "compact_ok": False}
                 for rid, status in con.execute("SELECT run_id, status FROM ingestion_runs")}
        for rid, count in con.execute(
            "SELECT run_id, COUNT(*) FROM ingestion_batches "
            "WHERE status NOT IN ('success','superseded') GROUP BY run_id"
        ):
            if rid in state:
                state[rid]["incomplete"] = int(count)
        for (rid,) in con.execute(
            "SELECT DISTINCT run_id FROM ingestion_batches "
            "WHERE dataset='compact' AND status='success'"
        ):
            if rid in state:
                state[rid]["compact_ok"] = True
    finally:
        con.close()
    return state


def _ready_for_cleanup(state: dict, run_id: str) -> bool:
    """``staging_cleanup.run_ready_for_staging_cleanup`` 的批量等价实现。"""
    info = state.get(run_id)
    if info is None:
        return False
    if info["status"] not in ("success", "warning", "degraded", "failed"):
        return False
    if info["incomplete"] > 0:
        return False
    return info["compact_ok"]


def _active_lock_runs(cfg) -> set[str]:
    """还在被持有的 run 锁。

    湖侧 ``is_locked`` 每次探锁约 2 秒（582 个锁顺序探要二十分钟），这里改读
    ``*.lock.holder.json`` 的 pid 判活：实测 582 个锁文件里只有 12 个带持有记录，
    且 pid 全部已退出。没有持有记录的锁文件视为不活跃——它只可能来自
    ``record_holder=False`` 的短任务，而下面要动的 run 一律是终态作业。
    """
    lock_dir = Path(cfg.meta_root) / "locks"
    active: set[str] = set()
    for holder in lock_dir.glob("*.lock.holder.json"):
        try:
            pid = int(json.loads(holder.read_text(encoding="utf-8"))["pid"])
            if psutil.pid_exists(pid) and psutil.Process(pid).is_running():
                active.add(holder.name.split(".lock.holder.json")[0])
        except Exception:
            continue
    return active


def _in_use_reason(cfg, state, run_id: str, holds: set[str],
                   active_locks: set[str]) -> str | None:
    if f"staging/{run_id}" in holds:
        return "hold"
    if run_id in active_locks:
        return "active_run_lock"
    info = state.get(run_id)
    if info is None:
        return "orphan"
    if info["status"] == "running":
        return "running"
    if not _ready_for_cleanup(state, run_id):
        return "unfinished_or_not_compacted"
    return None


_CURATED_KEYS: dict[str, pl.DataFrame] = {}


def _curated_keys(cfg, dataset: str) -> pl.DataFrame | None:
    """每个数据集只读一次 curated 的业务键（同一数据集下几十个 run 复用）。

    逐 run 重扫一遍 curated 会把 290MB 的日线表读几十次，既慢又容易被 OOM 打断。
    """
    if dataset in _CURATED_KEYS:
        return _CURATED_KEYS[dataset]
    root = _curated_root(cfg, dataset)
    files = [str(f).replace("\\", "/") for f in root.rglob("*.parquet")] if root.exists() else []
    if not files:
        return None
    frame = (pl.scan_parquet(files, extra_columns="ignore")
             .select("symbol", "trade_date")
             .unique()
             .collect())
    _CURATED_KEYS[dataset] = frame
    return frame


def _covered_by_curated(cfg, dataset: str, keys: pl.DataFrame) -> tuple[bool, int]:
    """keys 里的 (symbol, trade_date) 是否全部已在 curated 中。"""
    curated = _curated_keys(cfg, dataset)
    if curated is None:
        return False, keys.height
    missing = keys.join(curated, on=["symbol", "trade_date"], how="anti")
    return missing.height == 0, missing.height


def collect_compacted(cfg, state, active_locks):
    idle, kept = [], []
    with resource_holds(cfg.meta_root, dry_run=True) as holds:
        for dataset, run_id, run_dir, files in _iter_staging_runs(cfg.staging_root):
            if not _ready_for_cleanup(state, run_id):
                continue
            reason = _in_use_reason(cfg, state, run_id, holds, active_locks)
            record = {"dataset": dataset, "run_id": run_id, "files": len(files),
                      "bytes": _size(files), "dir": str(run_dir)}
            (idle if reason is None else kept).append({**record, "reason": reason})
    return idle, kept


def collect_failed(cfg, state, time_budget: float, active_locks):
    kept, candidates, skipped = [], [], []
    deadline = time.monotonic() + time_budget
    for dataset, run_id, run_dir, files in _iter_staging_runs(cfg.staging_root):
        if _ready_for_cleanup(state, run_id):
            continue
        info = state.get(run_id)
        record = {"dataset": dataset, "run_id": run_id, "files": len(files),
                  "bytes": _size(files), "dir": str(run_dir),
                  "status": (info or {}).get("status")}
        if info is None or info["status"] == "running":
            kept.append({**record, "reason": "orphan" if info is None else "running"})
            continue
        if run_id in active_locks:
            kept.append({**record, "reason": "active_run_lock"})
            continue
        if info["incomplete"] == 0:
            skipped.append({**record, "reason": "已完成未 compact，交给 cne run compact"})
            continue
        if dataset not in BAR_LIKE:
            kept.append({**record, "reason": "非行情类数据集，键不足以判定覆盖"})
            continue
        if time.monotonic() > deadline:
            kept.append({**record, "reason": "超出时间预算，未核对"})
            continue
        try:
            keys = (
                pl.scan_parquet([str(f).replace("\\", "/") for f in files],
                                extra_columns="ignore")
                .select("symbol", "trade_date")
                .unique()
                .collect()
            )
        except Exception as exc:  # 文件损坏或列缺失：宁可保留
            kept.append({**record, "reason": f"读取失败 {type(exc).__name__}"})
            continue
        ok, missing = _covered_by_curated(cfg, dataset, keys)
        if ok:
            candidates.append({**record, "keys": keys.height})
        else:
            kept.append({**record, "reason": f"curated 缺 {missing} 条键（唯一副本）"})
    return candidates, kept, skipped


def _move(cfg, items, tag: str) -> dict:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    trash = Path(cfg.meta_root) / "staging_reclaim" / f"{stamp}-{tag}"
    journal_path = Path(cfg.meta_root) / "staging_reclaim" / f"{stamp}-{tag}.json"
    moved, freed = [], 0
    for item in items:
        src = Path(item["dir"])
        if not src.exists():
            continue
        dst = trash / item["dataset"] / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        freed += item["bytes"]
        moved.append({k: item[k] for k in ("dataset", "run_id", "files", "bytes")})
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal_path.write_text(
        json.dumps({"tag": tag, "at": stamp, "moved": moved,
                    "reclaimed_bytes": freed, "trash": str(trash)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"moved": len(moved), "files": sum(m["files"] for m in moved),
            "bytes": freed, "trash": str(trash), "journal": str(journal_path)}


def _summary(title: str, items) -> None:
    if not items:
        print(f"{title}: 0")
        return
    by_ds = Counter(i["dataset"] for i in items)
    print(f"{title}: {len(items)} runs / {sum(i['files'] for i in items)} files / "
          f"{sum(i['bytes'] for i in items)/1e6:.1f} MB")
    for name, count in by_ds.most_common(6):
        print(f"    {name:24s} {count}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", choices=("compacted", "failed", "all"), default="all")
    ap.add_argument("--apply", action="store_true", help="真的移动（默认只预览）")
    ap.add_argument("--time-budget", type=float, default=300.0,
                    help="failed 模式核对覆盖率的时间上限（秒）")
    args = ap.parse_args()

    cfg = _cfg(args.config)
    state = _bulk_state(cfg)
    active_locks = _active_lock_runs(cfg)
    print(f"staging: {cfg.staging_root}")
    print(f"manifest: {len(state)} runs | 活跃锁 {len(active_locks)}\n")

    report = {}
    if args.kind in ("compacted", "all"):
        idle, kept = collect_compacted(cfg, state, active_locks)
        _summary("可回收（已 compact、无占用）", idle)
        if kept:
            print(f"    跳过 {len(kept)} 个（被占用/hold）")
        report["compacted"] = idle
        if args.apply and idle:
            print("  ->", json.dumps(_move(cfg, idle, "compacted"), ensure_ascii=False))

    if args.kind in ("failed", "all"):
        print()
        candidates, kept, skipped = collect_failed(cfg, state, args.time_budget, active_locks)
        _summary("可回收（未完成批次，但键已被 curated 覆盖）", candidates)
        if skipped:
            print(f"    另有 {len(skipped)} 个已完成未 compact，交给 cne run compact")
        if kept:
            print(f"    保留 {len(kept)} 个：")
            reasons = Counter(i["reason"] for i in kept)
            for reason, count in reasons.most_common(6):
                print(f"      {reason:40s} {count}")
        report["failed"] = candidates
        report["kept"] = kept
        if args.apply and candidates:
            print("  ->", json.dumps(_move(cfg, candidates, "failed"), ensure_ascii=False))

    if not args.apply:
        total = sum(len(v) for k, v in report.items() if k != "kept")
        print(f"\n[dry-run] 共 {total} 个 run 可回收；加 --apply 执行（只移动到回收站）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
