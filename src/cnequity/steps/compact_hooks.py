"""Per-dataset steps of ``compact``, kept out of the generic publish loop.

``steps.finalize.step_compact`` merges, gates and commits every staged
dataset the same way. A few datasets need one more thing at a fixed point of
that sequence — a cross-dataset contract before the merge, a cache to retire
after it, evidence to confirm once the generation is current. Those used to be
``if ds == "…"`` branches inside the loop; they are registered here instead,
so the loop names no dataset and a new special case is one entry, not another
branch in the publish path.

Each hook is the code that used to sit inline, moved as is.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from cnequity.config import Config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BeforeMerge:
    """What a pre-merge hook hands back to the compact loop."""

    #: Staged files still to merge (a hook may quarantine some).
    files: list[Path]
    findings: list[dict]


@dataclass(frozen=True)
class CompactHooks:
    #: ``(config, run_id, staged_files, revisions, committed_root, files) -> BeforeMerge``;
    #: ``staged_files(dataset)`` lists that dataset's publishable staging in this run.
    before_merge: Callable[..., BeforeMerge] | None = None
    #: ``(config, merged_files) -> None``, after the mutable candidate is written.
    after_merge: Callable[[Config, list[Path]], None] | None = None
    #: ``(config, dataset, run_id) -> None``, after the dataset's revision is committed.
    after_commit: Callable[[Config, str, str], None] | None = None


def _daily_bar_contracts(
    config: Config,
    run_id: str,
    staged_files: Callable[[str], list[Path]],
    revisions: Any,
    committed_root: Path,
    files: list[Path],
) -> BeforeMerge:
    # Rules that need the previous close or the corporate actions
    # can only be checked where staged rows meet the committed lake.
    from cnequity.storage.staged_contracts import enforce_daily_bar_contracts

    staged_action_files = staged_files("corporate_actions")
    staged_status_files = staged_files("trading_status")
    findings = enforce_daily_bar_contracts(
        config,
        run_id,
        files,
        committed_root=committed_root,
        actions_root=revisions.current_root("corporate_actions"),
        instruments_root=revisions.current_root("instruments"),
        status_root=revisions.current_root("trading_status"),
        staged_status=(
            pl.concat(
                [
                    pl.read_parquet(f).select("symbol", "trade_date", "status", "source")
                    for f in staged_status_files
                ],
                how="vertical_relaxed",
            )
            if staged_status_files
            else None
        ),
        staged_actions=(
            pl.concat(
                [pl.read_parquet(f).select("symbol", "ex_date") for f in staged_action_files],
                how="vertical_relaxed",
            )
            if staged_action_files
            else None
        ),
    )
    return BeforeMerge(files=[f for f in files if f.exists()], findings=list(findings))


def _retire_daily_bar_previews(config: Config, merged_files: list[Path]) -> None:
    if not merged_files:
        return
    from cnequity.research.preview import retire_preview_symbols

    try:
        published_symbols = (
            pl.concat(
                [
                    pl.read_parquet(path, columns=["symbol"])
                    for path in merged_files
                    if path.exists()
                ],
                how="vertical_relaxed",
            )
            .get_column("symbol")
            .unique()
            .to_list()
        )
    except (OSError, ValueError, pl.exceptions.PolarsError):
        published_symbols = []
    retire_preview_symbols(config, [str(symbol) for symbol in published_symbols])


def _confirm_derivative_receipts(config: Config, dataset: str, _run_id: str) -> None:
    from cnequity.storage.derivative_evidence import confirm_receipts

    confirm_receipts(config, dataset)


def _publish_st_history_receipt(config: Config, dataset: str, run_id: str) -> None:
    """Sign the interval table once this run's ``st_history`` generation lands.

    ``after_commit`` fires only for a dataset this run compacted from staging,
    so a daily core run that imported no intervals signs nothing. The receipt
    must certify the symbol set the import actually queried (never-ST symbols
    answered empty, they are not missing), so the step's run-scoped
    ``st_history_checked`` record is handed in by ``run_id``; a missing record
    falls back to the re-sign path (prior receipt's list). The table can still
    fail coverage (empty, a SH/SZ name short, instruments absent): that is a
    ``ValueError``, and the gate reports it as missing/stale/drift — the
    re-import signal. Failing the compact over an unsignable receipt would
    only bury the rows that did land.
    """
    from cnequity.quality.st_history import publish_st_history_receipt

    try:
        from cnequity.quality.st_history import read_checked_symbols

        checked = read_checked_symbols(config, run_id)
        publish_st_history_receipt(config, checked_symbols=checked)
    except (OSError, ValueError) as exc:
        # 读记录失败与签收据失败同等降级：让闸门报 missing/stale，不拖垮 compact。
        logger.warning("st_history receipt not published: %s", exc)


COMPACT_HOOKS: dict[str, CompactHooks] = {
    "daily_bars": CompactHooks(
        before_merge=_daily_bar_contracts,
        after_merge=_retire_daily_bar_previews,
    ),
    "futures_bars": CompactHooks(after_commit=_confirm_derivative_receipts),
    "option_bars": CompactHooks(after_commit=_confirm_derivative_receipts),
    "st_history": CompactHooks(after_commit=_publish_st_history_receipt),
}

_NO_HOOKS = CompactHooks()


def hooks_for(dataset: str) -> CompactHooks:
    return COMPACT_HOOKS.get(dataset, _NO_HOOKS)
