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
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from cnequity.domain.datasets import DATASETS
from cnequity.storage.lifecycle.resources import resource_holds
from cnequity.storage.staging_cleanup import (
    active_lock_runs,
    manifest_state,
    ready_from_state,
)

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
    state = manifest_state(Path(cfg.manifest_path))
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

            if kind in ("compacted", "all") and ready_from_state(state, run.run_id):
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
