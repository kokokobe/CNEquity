"""Reclaim staging that neither ``run clean`` nor ``run compact`` can dispose of.

Two commands decide the fate of staging, and each leaves a gap the other does not
fill:

- ``cne run clean`` deletes only batches a successful compact already merged
  (``run_ready_for_staging_cleanup``);
- ``cne run compact`` publishes only runs whose batches are finished, leaving
  unfinished ones to ``cne run retry``.

A failed or killed run satisfies neither test, so its half-written batches stay in
staging forever. They are expensive to keep: the storage preview in the dashboard
has to read every one of them before it can offer a deletion, which is how a lake
with a few hundred leftovers ends up with a preview nobody can finish.

This module reclaims them in two groups:

``compacted``
    Terminal run, no incomplete batches, a successful compact batch, no live lock
    -- exactly the selection ``cne run clean`` would offer as its staging question.

``failed``
    Unfinished batches. These may hold the only copy of what was fetched (a
    history backfill interrupted halfway), so status alone is not enough: a run is
    reclaimed only when every ``(symbol, trade_date)`` it staged is already in the
    lake. One key missing keeps the whole run and names the shortfall.

Both groups are *moved*, never deleted: ``meta/staging_reclaim/<stamp>-<tag>/``
keeps the batches and ``<stamp>-<tag>.json`` records what moved, so a mistake is
a move back rather than a re-fetch.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
import psutil

from cnequity.domain.datasets import DATASETS
from cnequity.storage.lifecycle.resources import resource_holds

TERMINAL_STATUSES = ("success", "warning", "degraded", "failed")

# Datasets whose primary key is exactly (symbol, trade_date): a staged row is
# covered when the lake holds the same key. For anything else the key cannot
# decide coverage, so those runs are kept rather than guessed at.
KEYED_BY_SYMBOL_DAY = frozenset(
    {
        "adj_factors",
        "daily_bars",
        "fund_flow",
        "index_bars",
        "margin_trading",
        "market_breadth",
        "northbound_holdings",
        "sector_bars",
        "sector_fund_flow",
        "trading_status",
        "valuation_metrics",
    }
)


@dataclass
class StagingRun:
    dataset: str
    run_id: str
    path: Path
    files: int
    bytes: int

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "run_id": self.run_id,
            "files": self.files,
            "bytes": self.bytes,
        }


@dataclass
class ReclaimPlan:
    compacted: list[StagingRun] = field(default_factory=list)
    failed: list[StagingRun] = field(default_factory=list)
    kept: list[dict] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)

    def selected(self, kind: str) -> list[StagingRun]:
        if kind == "compacted":
            return list(self.compacted)
        if kind == "failed":
            return list(self.failed)
        return [*self.compacted, *self.failed]

    def to_dict(self) -> dict:
        return {
            "compacted": [run.to_dict() for run in self.compacted],
            "failed": [run.to_dict() for run in self.failed],
            "kept": list(self.kept),
            "skipped": list(self.skipped),
        }


def iter_staging_runs(staging_root: Path):
    for dataset_dir in sorted(staging_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        for run_dir in sorted(dataset_dir.glob("run_id=*")):
            files = list(run_dir.glob("*.parquet"))
            if files:
                yield StagingRun(
                    dataset=dataset_dir.name,
                    run_id=run_dir.name.split("=", 1)[1],
                    path=run_dir,
                    files=len(files),
                    bytes=sum(path.stat().st_size for path in files),
                )


def bulk_state(manifest_path: Path) -> dict[str, dict]:
    """Status, incomplete batches and successful compact, in three queries.

    The lake asks these one run at a time -- ``incomplete_batch_count`` and
    ``_has_successful_step`` each open their own connection -- which is most of
    the cost of a preview over several hundred runs.
    """
    con = sqlite3.connect(f"file:{Path(manifest_path).as_posix()}?mode=ro", uri=True)
    try:
        state = {
            run_id: {"status": status, "incomplete": 0, "compacted": False}
            for run_id, status in con.execute("SELECT run_id, status FROM ingestion_runs")
        }
        for run_id, count in con.execute(
            "SELECT run_id, COUNT(*) FROM ingestion_batches "
            "WHERE status NOT IN ('success','superseded') GROUP BY run_id"
        ):
            if run_id in state:
                state[run_id]["incomplete"] = int(count)
        for (run_id,) in con.execute(
            "SELECT DISTINCT run_id FROM ingestion_batches "
            "WHERE dataset='compact' AND status='success'"
        ):
            if run_id in state:
                state[run_id]["compacted"] = True
    finally:
        con.close()
    return state


def ready_for_cleanup(state: dict, run_id: str) -> bool:
    """``staging_cleanup.run_ready_for_staging_cleanup``, answered from bulk_state."""
    info = state.get(run_id)
    if info is None or info["status"] not in TERMINAL_STATUSES:
        return False
    return info["incomplete"] == 0 and info["compacted"]


def active_lock_runs(meta_root: Path) -> set[str]:
    """Run locks whose recorded holder is still alive.

    ``is_locked`` probes a lock for about two seconds; over five hundred runs that
    is twenty minutes of preview, and probing them in threads only trades the wait
    for GIL contention. The holder note answers the same question in milliseconds,
    and a lock file without one belongs to a short-lived task that never recorded
    itself -- none of those can still be running the terminal runs reclaimed here.
    """
    active: set[str] = set()
    for holder in (Path(meta_root) / "locks").glob("*.lock.holder.json"):
        try:
            pid = int(json.loads(holder.read_text(encoding="utf-8"))["pid"])
            if psutil.pid_exists(pid) and psutil.Process(pid).is_running():
                active.add(holder.name.split(".lock.holder.json")[0])
        except (OSError, ValueError, KeyError, psutil.Error):
            continue
    return active


def _lake_keys(cfg, dataset: str, cache: dict[str, pl.DataFrame | None]):
    if dataset in cache:
        return cache[dataset]
    spec = DATASETS.get(dataset)
    layer = getattr(spec, "layer", "curated") if spec else "curated"
    root = Path(cfg.derived_root if layer == "derived" else cfg.curated_root) / dataset
    files = [str(path).replace("\\", "/") for path in root.rglob("*.parquet")]
    frame = None
    if files:
        try:
            frame = (
                pl.scan_parquet(files, extra_columns="ignore")
                .select("symbol", "trade_date")
                .unique()
                .collect()
            )
        except pl.exceptions.PolarsError:
            # No symbol column (market_breadth is keyed by metric_id) or an
            # unreadable partition: the key cannot prove coverage for this
            # dataset, so its runs stay put rather than being guessed at.
            frame = None
    cache[dataset] = frame
    return frame


def _missing_keys(cfg, dataset: str, run: StagingRun, cache) -> int | None:
    """How many staged keys the lake does not have, or None when unreadable."""
    lake = _lake_keys(cfg, dataset, cache)
    if lake is None:
        return None
    try:
        staged = (
            pl.scan_parquet(
                [str(path).replace("\\", "/") for path in run.path.glob("*.parquet")],
                extra_columns="ignore",
            )
            .select("symbol", "trade_date")
            .unique()
            .collect()
        )
    except pl.exceptions.PolarsError:
        return None
    return staged.join(lake, on=["symbol", "trade_date"], how="anti").height


def plan(
    cfg,
    *,
    kind: str = "all",
    time_budget: float = 300.0,
) -> ReclaimPlan:
    """Which staging can be reclaimed, and why the rest cannot."""
    state = bulk_state(Path(cfg.manifest_path))
    locks = active_lock_runs(Path(cfg.meta_root))
    result = ReclaimPlan()
    cache: dict[str, pl.DataFrame | None] = {}
    deadline = time.monotonic() + time_budget

    with resource_holds(Path(cfg.meta_root), dry_run=True) as holds:
        for run in iter_staging_runs(Path(cfg.staging_root)):
            if f"staging/{run.run_id}" in holds:
                result.kept.append({**run.to_dict(), "reason": "held"})
                continue

            info = state.get(run.run_id)
            if run.run_id in locks:
                result.kept.append({**run.to_dict(), "reason": "active_run_lock"})
                continue
            if info is None:
                result.kept.append({**run.to_dict(), "reason": "not_in_manifest"})
                continue
            if info["status"] == "running":
                result.kept.append({**run.to_dict(), "reason": "running"})
                continue

            if kind in ("compacted", "all") and ready_for_cleanup(state, run.run_id):
                result.compacted.append(run)
                continue

            if kind == "compacted":
                result.skipped.append({**run.to_dict(), "reason": "unfinished_batches"})
                continue

            if info["incomplete"] == 0:
                result.skipped.append(
                    {**run.to_dict(), "reason": "finished_but_not_compacted"}
                )
                continue
            if run.dataset not in KEYED_BY_SYMBOL_DAY:
                result.kept.append({**run.to_dict(), "reason": "key_cannot_prove_coverage"})
                continue
            if time.monotonic() > deadline:
                result.kept.append({**run.to_dict(), "reason": "out_of_time_budget"})
                continue

            missing = _missing_keys(cfg, run.dataset, run, cache)
            if missing is None:
                result.kept.append({**run.to_dict(), "reason": "staged_keys_unreadable"})
            elif missing:
                result.kept.append(
                    {**run.to_dict(), "reason": "lake_missing_keys", "missing_keys": missing}
                )
            else:
                result.failed.append(run)
    return result


def apply(cfg, runs: list[StagingRun], tag: str) -> dict:
    """Move the selected staging aside and record what moved."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = Path(cfg.meta_root) / "staging_reclaim"
    trash = base / f"{stamp}-{tag}"
    moved: list[dict] = []
    freed = 0
    for run in runs:
        if not run.path.exists():
            continue
        target = trash / run.dataset / run.path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run.path), str(target))
        moved.append(run.to_dict())
        freed += run.bytes
    base.mkdir(parents=True, exist_ok=True)
    journal = base / f"{stamp}-{tag}.json"
    journal.write_text(
        json.dumps(
            {"tag": tag, "at": stamp, "moved": moved, "reclaimed_bytes": freed,
             "trash": str(trash)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "moved": len(moved),
        "files": sum(item["files"] for item in moved),
        "reclaimed_bytes": freed,
        "trash": str(trash),
        "journal": str(journal),
    }
