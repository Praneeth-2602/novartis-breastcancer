"""Experiment table logger (Phase 0).

Logs every run: idea, change, registry C, trial-like C, stress C, paired delta,
wins out of folds, runtime. Mirrors the acceptance rule from the plan.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..utils import RESULTS_CSV, append_result


@dataclass
class ExperimentRecord:
    timestamp: str
    idea: str
    change: str
    registry_c: float
    trial_like_c: Optional[float] = None
    stress_c: Optional[float] = None
    paired_delta: Optional[float] = None
    wins_out_of_folds: Optional[int] = None
    runtime_sec: Optional[float] = None
    kept: bool = False
    notes: str = ""

    def to_row(self) -> dict:
        row = asdict(self)
        # Normalize None -> empty string for cleaner CSV
        return {k: ("" if v is None else v) for k, v in row.items()}


def log_experiment(
    *,
    idea: str,
    change: str,
    registry_c: float,
    trial_like_c: Optional[float] = None,
    stress_c: Optional[float] = None,
    paired_delta: Optional[float] = None,
    wins_out_of_folds: Optional[int] = None,
    runtime_sec: Optional[float] = None,
    kept: bool = False,
    notes: str = "",
    path: Path = RESULTS_CSV,
) -> ExperimentRecord:
    """Append one experiment row and return the record."""
    record = ExperimentRecord(
        timestamp=datetime.now(timezone.utc).isoformat(),
        idea=idea,
        change=change,
        registry_c=registry_c,
        trial_like_c=trial_like_c,
        stress_c=stress_c,
        paired_delta=paired_delta,
        wins_out_of_folds=wins_out_of_folds,
        runtime_sec=runtime_sec,
        kept=kept,
        notes=notes,
    )
    append_result(record.to_row(), path=path)
    return record


def acceptance_rule(
    paired_delta: Optional[float],
    trial_like_c: Optional[float],
    stress_c: Optional[float],
    baseline_trial_like: Optional[float] = None,
    baseline_stress: Optional[float] = None,
    min_delta: float = 0.002,
) -> bool:
    """Return True if a change clears the acceptance rule.

    Kept only if the paired delta is positive in most folds (handled by caller
    via wins_out_of_folds) and larger than min_delta, with no loss on the
    trial-like or stress scores versus baseline.
    """
    if paired_delta is None or paired_delta <= min_delta:
        return False
    if trial_like_c is not None and baseline_trial_like is not None:
        if trial_like_c < baseline_trial_like:
            return False
    if stress_c is not None and baseline_stress is not None:
        if stress_c < baseline_stress:
            return False
    return True
