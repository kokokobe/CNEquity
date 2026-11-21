"""The two judgements that decide what staging may leave the lake.

They are the whole safety story of `cne run reclaim`: a run goes only when the lake
already has every key it staged, or when a compact already merged it. Both are pure
functions over a manifest snapshot and a lock directory, so they are tested here
without a lake.
"""

from __future__ import annotations

import json
import os

from cnequity.storage.staging_reclaim import (
    active_lock_runs,
    iter_staging_runs,
    ready_for_cleanup,
)


def _state(**overrides):
    base = {"status": "failed", "incomplete": 3, "compacted": False}
    return {**base, **overrides}


def test_finished_and_compacted_is_ready():
    assert ready_for_cleanup({"r": _state(status="success", incomplete=0, compacted=True)}, "r")


def test_unfinished_batches_are_never_ready():
    # compact skips these, so the only copy may still be in staging.
    assert not ready_for_cleanup({"r": _state(incomplete=1, compacted=True)}, "r")


def test_without_a_successful_compact_batch_nothing_is_ready():
    assert not ready_for_cleanup({"r": _state(incomplete=0, compacted=False)}, "r")


def test_running_and_unknown_runs_are_not_ready():
    assert not ready_for_cleanup({"r": _state(status="running", incomplete=0, compacted=True)}, "r")
    assert not ready_for_cleanup({}, "missing")


def test_lock_counts_as_active_only_while_the_holder_lives(tmp_path):
    locks = tmp_path / "locks"
    locks.mkdir()
    (locks / "alive.lock").write_text("", encoding="utf-8")
    (locks / "alive.lock.holder.json").write_text(
        json.dumps({"pid": os.getpid()}), encoding="utf-8")
    (locks / "dead.lock").write_text("", encoding="utf-8")
    (locks / "dead.lock.holder.json").write_text(
        json.dumps({"pid": 999_999_999}), encoding="utf-8")
    (locks / "unrecorded.lock").write_text("", encoding="utf-8")

    assert active_lock_runs(tmp_path) == {"alive"}


def test_staging_runs_are_found_with_their_size(tmp_path):
    run_dir = tmp_path / "daily_bars" / "run_id=abc"
    run_dir.mkdir(parents=True)
    (run_dir / "part-1.parquet").write_bytes(b"x" * 10)
    (tmp_path / "daily_bars" / "run_id=empty").mkdir()

    runs = list(iter_staging_runs(tmp_path))

    assert [(run.dataset, run.run_id, run.files, run.bytes) for run in runs] == [
        ("daily_bars", "abc", 1, 10)
    ]
