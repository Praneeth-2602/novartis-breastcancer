"""Tests for D3: results.csv schema migration and new experiment logging."""

from pathlib import Path

import csv
import pytest

from src.evaluation.experiment_log import (
    ExperimentRecord,
    log_experiment,
    migrate_results_csv,
    SCHEMA_COLUMNS,
)
from src.utils import RESULTS_CSV

RESULTS_PATH = RESULTS_CSV

EXPECTED_COLUMNS = [
    "run_id", "timestamp", "phase", "idea", "description", "rule",
    "config_hash", "git_hash", "n_repeats", "n_folds",
    "registry_c", "registry_c_sd", "paired_delta", "paired_delta_se",
    "wins", "n_pairs", "trial_like_c", "trial_like_delta",
    "stress_c", "stress_delta", "stress_shift_c", "stress_shift_delta",
    "runtime_s", "kept", "reject_reason", "superseded",
]

OLD_IDEAS = {
    "baseline Cox (Phase 0 validation)",
    "Phase 1: per-STUDYTYPE rank-normalized Cox",
    "Phase 3: penalized Cox (L1, alpha=0.1)",
    "Phase 3: stability selection Cox",
}


def test_schema_columns_match_spec():
    """SCHEMA_COLUMNS must match the spec's column list exactly."""
    assert list(SCHEMA_COLUMNS) == EXPECTED_COLUMNS


def test_results_csv_has_all_new_columns():
    """After migration, results.csv must have all D3 schema columns."""
    migrate_results_csv()
    with RESULTS_PATH.open() as fh:
        header = fh.readline().strip().split(",")
    for col in EXPECTED_COLUMNS:
        assert col in header, f"Missing column: {col}"


def test_old_rows_are_superseded():
    """All pre-D3 rows must have superseded=True."""
    migrate_results_csv()
    with RESULTS_PATH.open() as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        assert row["superseded"] == "True", f"Row not superseded: {row['idea']}"


def test_old_ideas_preserved():
    """All old idea values must still be present after migration."""
    migrate_results_csv()
    with RESULTS_PATH.open() as fh:
        rows = list(csv.DictReader(fh))
    found_ideas = {row["idea"] for row in rows}
    for idea in OLD_IDEAS:
        assert idea in found_ideas, f"Old idea missing after migration: {idea}"


def test_new_columns_empty_on_old_rows():
    """New D3 columns must be empty on old (superseded) rows."""
    new_cols = ["registry_c_sd", "paired_delta_se", "n_pairs", "trial_like_delta",
                "stress_delta", "stress_shift_c", "stress_shift_delta",
                "reject_reason"]
    migrate_results_csv()
    with RESULTS_PATH.open() as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        if row["superseded"] == "True":
            for col in new_cols:
                assert row[col] == "", (
                    f"Old row has non-empty {col}: {row['idea']} = {row[col]!r}"
                )


def test_log_experiment_uses_new_schema():
    """A new experiment row must use the full D3 schema."""
    import tempfile, os
    tmp = Path(tempfile.mktemp(suffix=".csv"))
    try:
        log_experiment(
            idea="test experiment",
            phase="D3",
            description="test description",
            rule="robustness",
            config_hash="abc123",
            git_hash="def456",
            n_repeats=10,
            n_folds=5,
            registry_c=0.62,
            registry_c_sd=0.01,
            paired_delta=0.003,
            paired_delta_se=0.001,
            wins=30,
            n_pairs=50,
            trial_like_c=0.61,
            trial_like_delta=0.001,
            stress_c=0.60,
            stress_delta=0.002,
            stress_shift_c=0.59,
            stress_shift_delta=0.001,
            runtime_s=10.5,
            superseded=False,
            path=tmp,
        )
        with tmp.open() as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        assert len(rows) == 1
        row = rows[0]
        for col in EXPECTED_COLUMNS:
            assert col in row, f"Missing column in new row: {col}"
        assert row["superseded"] == "False"
        assert row["idea"] == "test experiment"
        assert row["phase"] == "D3"
        assert row["rule"] == "robustness"
        # kept/reject_reason are derived from accept()
        assert row["kept"] in ("True", "False")
    finally:
        tmp.unlink(missing_ok=True)


def test_experiment_record_to_row_has_all_columns():
    """ExperimentRecord.to_row() must return all SCHEMA_COLUMNS."""
    rec = ExperimentRecord(
        run_id="r1",
        timestamp="2026-12-20T00:00:00+00:00",
        phase="D3",
        idea="test",
        description="desc",
        rule="robustness",
        config_hash="abc",
        git_hash="def",
        n_repeats=10,
        n_folds=5,
        registry_c=0.62,
        registry_c_sd=0.01,
        paired_delta=0.003,
        paired_delta_se=0.001,
        wins=30,
        n_pairs=50,
        trial_like_c=0.61,
        trial_like_delta=0.001,
        stress_c=0.60,
        stress_delta=0.002,
        stress_shift_c=0.59,
        stress_shift_delta=0.001,
        runtime_s=10.5,
        kept=True,
        reject_reason="",
        superseded=False,
    )
    row = rec.to_row()
    for col in EXPECTED_COLUMNS:
        assert col in row, f"Missing field in to_row(): {col}"
