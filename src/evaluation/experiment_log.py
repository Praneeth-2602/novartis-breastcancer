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
            ["git", "rev-parse", "HEAD"], text=True, cwd=str(RESULTS_CSV.parent.parent.parent)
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
    """
    if not path.exists():
        return

    old_rows = read_results(path)
    if not old_rows:
        return

    # Check if already migrated (has run_id column)
    if old_rows and "run_id" in old_rows[0]:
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
    rule: Optional[str] = None,
    config_hash: Optional[str] = None,
    git_hash: Optional[str] = None,
    n_repeats: int = 10,
    n_folds: int = 5,
    registry_c: Optional[float] = None,
    registry_c_sd: Optional[float] = None,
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
    kept: bool = False,
    reject_reason: str = "",
    superseded: bool = False,
    path: Path = RESULTS_CSV,
) -> ExperimentRecord:
    """Append one experiment row using the D3 schema and return the record."""
    # Ensure the CSV is migrated before appending
    migrate_results_csv(path)

    if git_hash is None:
        git_hash = _current_git_hash()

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
        runtime_s=runtime_s,
        kept=kept,
        reject_reason=reject_reason,
        superseded=superseded,
    )
    append_result(record.to_row(), path=path)
    return record
