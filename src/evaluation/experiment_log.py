"""Experiment table logger (Phase 0 + D3).

Logs every run: idea, change, registry C, trial-like C, stress C, paired delta,
wins out of folds, runtime. Mirrors the acceptance rule from the plan.

D3 schema (results.csv):

    run_id, timestamp, phase, idea, description, rule, config_hash, git_hash,
    n_repeats, n_folds, registry_c, registry_c_sd, paired_delta, paired_delta_se,
    wins, n_pairs, trial_like_c, trial_like_delta, stress_c, stress_delta,
    stress_shift_c, stress_shift_delta, runtime_s, kept, reject_reason, superseded

Old rows are kept with superseded=True and empty values for new columns.
"""

from __future__ import annotations

import csv
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from ..utils import RESULTS_CSV, append_result, read_results

# Full D3 schema column order (spec Section 1 / D3).
SCHEMA_COLUMNS = [
    "run_id",
    "timestamp",
    "phase",
    "idea",
    "description",
    "rule",
    "config_hash",
    "git_hash",
    "n_repeats",
    "n_folds",
    "registry_c",
    "registry_c_sd",
    "pooled_per_repeat_registry_c",
    "paired_delta",
    "paired_delta_se",
    "wins",
    "n_pairs",
    "trial_like_c",
    "trial_like_delta",
    "stress_c",
    "stress_delta",
    "stress_shift_c",
    "stress_shift_delta",
    "robust_delta_floor",
    "runtime_s",
    "kept",
    "reject_reason",
    "superseded",
]

# Columns that existed pre-D3 (from the Phase 0 schema).
# 'notes' is not carried into the D3 schema; its content is subsumed by 'description'.
OLD_COLUMNS = [
    "timestamp", "idea", "change", "registry_c", "trial_like_c", "stress_c",
    "paired_delta", "wins_out_of_folds", "runtime_sec", "kept",
]

# Mapping from old column names to new column names.
COLUMN_RENAME = {
    "change": "description",
    "wins_out_of_folds": "wins",
    "runtime_sec": "runtime_s",
}


def _current_git_hash() -> Optional[str]:
    """Return the current git commit hash, or None if unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=str(RESULTS_CSV.parent.parent)
        ).strip()
    except Exception:
        return None


@dataclass
class ExperimentRecord:
    run_id: str
    timestamp: str
    phase: str
    idea: str
    description: str
    rule: Optional[str] = None
    config_hash: Optional[str] = None
    git_hash: Optional[str] = None
    n_repeats: int = 10
    n_folds: int = 5
    registry_c: Optional[float] = None
    registry_c_sd: Optional[float] = None
    pooled_per_repeat_registry_c: Optional[float] = None
    paired_delta: Optional[float] = None
    paired_delta_se: Optional[float] = None
    wins: Optional[int] = None
    n_pairs: Optional[int] = None
    trial_like_c: Optional[float] = None
    trial_like_delta: Optional[float] = None
    stress_c: Optional[float] = None
    stress_delta: Optional[float] = None
    stress_shift_c: Optional[float] = None
    stress_shift_delta: Optional[float] = None
    robust_delta_floor: Optional[float] = None
    runtime_s: Optional[float] = None
    kept: bool = False
    reject_reason: str = ""
    superseded: bool = False

    def to_row(self) -> dict:
        """Return a dict with all SCHEMA_COLUMNS, missing values as empty string."""
        row = asdict(self)
        # Normalize None -> empty string for cleaner CSV
        out = {}
        for col in SCHEMA_COLUMNS:
            v = row.get(col, "")
            out[col] = "" if v is None else v
        return out


def migrate_results_csv(path: Path = RESULTS_CSV) -> None:
    """Migrate the existing results.csv to the D3 schema.

    Old rows are preserved with superseded=True and empty values for new
    columns. Old column names are renamed to their D3 equivalents.

    Idempotent: if the CSV is already in D3 format but missing columns
    from the current SCHEMA_COLUMNS (e.g. a newly added column), those
    columns are added with empty values.
    """
    if not path.exists():
        return

    old_rows = read_results(path)
    if not old_rows:
        return

    # Check if already migrated (has run_id column)
    already_migrated = old_rows and "run_id" in old_rows[0]

    if already_migrated:
        # Add any missing columns from SCHEMA_COLUMNS with empty values
        missing = [col for col in SCHEMA_COLUMNS if col not in old_rows[0]]
        if not missing:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=SCHEMA_COLUMNS)
            writer.writeheader()
            for row in old_rows:
                for col in missing:
                    row.setdefault(col, "")
                writer.writerow({col: row.get(col, "") for col in SCHEMA_COLUMNS})
        return

    new_rows = []
    for row in old_rows:
        new_row = {col: "" for col in SCHEMA_COLUMNS}
        for old_col in OLD_COLUMNS:
            if old_col in row:
                new_col = COLUMN_RENAME.get(old_col, old_col)
                new_row[new_col] = row[old_col]
        new_row["run_id"] = str(uuid.uuid4())
        new_row["superseded"] = "True"
        new_rows.append(new_row)

    # Write back with the new schema
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCHEMA_COLUMNS)
        writer.writeheader()
        for row in new_rows:
            writer.writerow(row)


def log_experiment(
    *,
    idea: str,
    phase: str,
    description: str,
    rule: str,
    config_hash: Optional[str] = None,
    git_hash: Optional[str] = None,
    n_repeats: int = 10,
    n_folds: int = 5,
    registry_c: Optional[float] = None,
    registry_c_sd: Optional[float] = None,
    pooled_per_repeat_registry_c: Optional[float] = None,
    paired_delta: Optional[float] = None,
    paired_delta_se: Optional[float] = None,
    wins: Optional[int] = None,
    n_pairs: Optional[int] = None,
    trial_like_c: Optional[float] = None,
    trial_like_delta: Optional[float] = None,
    stress_c: Optional[float] = None,
    stress_delta: Optional[float] = None,
    stress_shift_c: Optional[float] = None,
    stress_shift_delta: Optional[float] = None,
    runtime_s: Optional[float] = None,
    robust_delta_floor: Optional[float] = None,
    superseded: bool = False,
    path: Path = RESULTS_CSV,
) -> ExperimentRecord:
    """Append one experiment row using the D3 schema and return the record.

    ``kept`` and ``reject_reason`` are always derived from :func:`accept`
    — never set by hand.
    """
    # Ensure the CSV is migrated before appending
    migrate_results_csv(path)

    if git_hash is None:
        git_hash = _current_git_hash()

    # Build a record-like object for accept() evaluation
    _row_for_accept = ExperimentRecord(
        run_id="",
        timestamp="",
        phase=phase,
        idea=idea,
        description=description,
        rule=rule,
        paired_delta=paired_delta,
        wins=wins,
        n_pairs=n_pairs,
        trial_like_c=trial_like_c,
        trial_like_delta=trial_like_delta,
        stress_c=stress_c,
        stress_delta=stress_delta,
        stress_shift_c=stress_shift_c,
        stress_shift_delta=stress_shift_delta,
    )

    kept, reject_reason = accept_reason(_row_for_accept, rule, robust_delta_floor=robust_delta_floor)

    record = ExperimentRecord(
        run_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc).isoformat(),
        phase=phase,
        idea=idea,
        description=description,
        rule=rule,
        config_hash=config_hash,
        git_hash=git_hash,
        n_repeats=n_repeats,
        n_folds=n_folds,
        registry_c=registry_c,
        registry_c_sd=registry_c_sd,
        pooled_per_repeat_registry_c=pooled_per_repeat_registry_c,
        paired_delta=paired_delta,
        paired_delta_se=paired_delta_se,
        wins=wins,
        n_pairs=n_pairs,
        trial_like_c=trial_like_c,
        trial_like_delta=trial_like_delta,
        stress_c=stress_c,
        stress_delta=stress_delta,
        stress_shift_c=stress_shift_c,
        stress_shift_delta=stress_shift_delta,
        robust_delta_floor=robust_delta_floor,
        runtime_s=runtime_s,
        kept=kept,
        reject_reason=reject_reason,
        superseded=superseded,
    )
    append_result(record.to_row(), path=path)
    return record


def accept(row, rule: str, robust_delta_floor: Optional[float] = None) -> bool:
    """Return True if the experiment clears the acceptance rule.

    Parameters
    ----------
    row : ExperimentRecord or dict-like
        Must have attributes/keys: paired_delta, wins, trial_like_delta,
        stress_delta, stress_shift_delta.
    rule : str
        Either "performance" or "robustness".
    robust_delta_floor : float, optional
        Minimum paired_delta for robustness rule (default -0.003).
        Widened to -0.010 for E2 (deliberately simpler model).

    Returns
    -------
    bool

    Raises
    ------
    ValueError
        If rule is unknown.
    """
    tol = 0.002

    def _get(obj, name):
        if hasattr(obj, name):
            return getattr(obj, name)
        return obj.get(name)

    paired_delta = _get(row, "paired_delta")
    wins = _get(row, "wins")
    trial_like_delta = _get(row, "trial_like_delta")
    stress_delta = _get(row, "stress_delta")
    stress_shift_delta = _get(row, "stress_shift_delta")

    no_harm = (
        (trial_like_delta is None or trial_like_delta >= -tol)
        and (stress_delta is None or stress_delta >= -tol)
        and (stress_shift_delta is None or stress_shift_delta >= -tol)
    )

    if rule == "performance":
        return (
            paired_delta is not None
            and paired_delta >= 0.002
            and wins is not None
            and wins >= 30
            and no_harm
        )
    if rule == "robustness":
        floor = robust_delta_floor if robust_delta_floor is not None else -0.003
        helps = (
            (trial_like_delta is not None and trial_like_delta >= 0.002)
            or (stress_delta is not None and stress_delta >= 0.002)
            or paired_delta == 0.0  # baseline vs itself is the reference
        )
        return (
            paired_delta is not None
            and paired_delta >= floor
            and helps
            and no_harm
        )
    raise ValueError(f"Unknown rule: {rule!r}")


def accept_reason(row, rule: str, robust_delta_floor: Optional[float] = None) -> tuple[bool, str]:
    """Return (kept, reject_reason) from accept().

    kept and reject_reason are always derived from accept(); never set by hand.
    """
    kept = accept(row, rule, robust_delta_floor=robust_delta_floor)
    if kept:
        return True, ""

    tol = 0.002
    floor = robust_delta_floor if robust_delta_floor is not None else -0.003
    reasons = []

    def _get(obj, name):
        if hasattr(obj, name):
            return getattr(obj, name)
        return obj.get(name)

    paired_delta = _get(row, "paired_delta")
    wins = _get(row, "wins")
    trial_like_delta = _get(row, "trial_like_delta")
    stress_delta = _get(row, "stress_delta")
    stress_shift_delta = _get(row, "stress_shift_delta")

    if paired_delta is None:
        reasons.append("missing paired_delta")
    elif rule == "performance" and paired_delta < 0.002:
        reasons.append(f"paired_delta {paired_delta:.4f} < 0.002")
    elif rule == "robustness" and paired_delta < floor:
        reasons.append(f"paired_delta {paired_delta:.4f} < {floor:.3f}")

    if rule == "performance" and (wins is None or wins < 30):
        reasons.append(f"wins {wins} < 30")

    if trial_like_delta is not None and trial_like_delta < -tol:
        reasons.append(f"trial_like_delta {trial_like_delta:.4f} < -{tol}")
    if stress_delta is not None and stress_delta < -tol:
        reasons.append(f"stress_delta {stress_delta:.4f} < -{tol}")
    if stress_shift_delta is not None and stress_shift_delta < -tol:
        reasons.append(f"stress_shift_delta {stress_shift_delta:.4f} < -{tol}")

    if rule == "robustness":
        helps = (
            (trial_like_delta is not None and trial_like_delta >= 0.002)
            or (stress_delta is not None and stress_delta >= 0.002)
        )
        if not helps:
            reasons.append("no improvement in trial_like_delta or stress_delta")

    if not reasons:
        reasons.append("rejected by accept()")

    return False, "; ".join(reasons)


def check_duplicate_members(oof_predictions: dict[str, np.ndarray]) -> None:
    """Duplicate-member guard.

    All pairwise Spearman of OOF predictions between different experiments'
    members must be below 0.999. Fail loudly on any exception — no blanket
    try/except.
    """
    from scipy.stats import spearmanr

    names = list(oof_predictions.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            name1, name2 = names[i], names[j]
            o1 = np.asarray(oof_predictions[name1], dtype=float).ravel()
            o2 = np.asarray(oof_predictions[name2], dtype=float).ravel()
            if len(o1) != len(o2):
                raise ValueError(
                    f"OOF length mismatch: {name1} ({len(o1)}) vs {name2} ({len(o2)})"
                )
            rho, _ = spearmanr(o1, o2)
            if rho is not None and rho >= 0.999:
                raise ValueError(
                    f"Duplicate members detected: {name1} and {name2} have "
                    f"Spearman {rho:.6f} >= 0.999"
                )
