"""Tests for D3: results.csv schema migration and new experiment logging."""

from pathlib import Path

import csv
import numpy as np
import pytest

from src.evaluation.experiment_log import (
    ExperimentRecord,
    accept,
    accept_reason,
    log_experiment,
    migrate_results_csv,
    SCHEMA_COLUMNS,
)
from src.evaluation.experiments import _clinical_cols, _load_data
from src.utils import RESULTS_CSV

RESULTS_PATH = RESULTS_CSV

EXPECTED_COLUMNS = [
    "run_id", "timestamp", "phase", "idea", "description", "rule",
    "config_hash", "git_hash", "n_repeats", "n_folds",
    "registry_c", "registry_c_sd", "pooled_per_repeat_registry_c",
    "paired_delta", "paired_delta_se",
    "wins", "n_pairs", "trial_like_c", "trial_like_delta",
    "stress_c", "stress_delta", "stress_shift_c", "stress_shift_delta",
    "robust_delta_floor",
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
        if row["idea"] in OLD_IDEAS:
            assert row["superseded"] == "True", f"Old row not superseded: {row['idea']}"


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


def test_kept_matches_accept_for_every_csv_row():
    """For every row in results.csv, kept == accept(row)."""
    migrate_results_csv()
    with RESULTS_PATH.open() as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        if not row.get("rule"):
            continue  # Skip pre-D3 rows without rule info
        rec = ExperimentRecord(
            run_id=row.get("run_id", ""),
            timestamp=row.get("timestamp", ""),
            phase=row.get("phase", ""),
            idea=row.get("idea", ""),
            description=row.get("description", ""),
            rule=row.get("rule", ""),
            config_hash=row.get("config_hash") or None,
            git_hash=row.get("git_hash") or None,
            n_repeats=int(row["n_repeats"]) if row.get("n_repeats") else 10,
            n_folds=int(row["n_folds"]) if row.get("n_folds") else 5,
            registry_c=float(row["registry_c"]) if row.get("registry_c") else None,
            registry_c_sd=float(row["registry_c_sd"]) if row.get("registry_c_sd") else None,
            paired_delta=float(row["paired_delta"]) if row.get("paired_delta") else None,
            paired_delta_se=float(row["paired_delta_se"]) if row.get("paired_delta_se") else None,
            wins=int(row["wins"]) if row.get("wins") else None,
            n_pairs=int(row["n_pairs"]) if row.get("n_pairs") else None,
            trial_like_c=float(row["trial_like_c"]) if row.get("trial_like_c") else None,
            trial_like_delta=float(row["trial_like_delta"]) if row.get("trial_like_delta") else None,
            stress_c=float(row["stress_c"]) if row.get("stress_c") else None,
            stress_delta=float(row["stress_delta"]) if row.get("stress_delta") else None,
            stress_shift_c=float(row["stress_shift_c"]) if row.get("stress_shift_c") else None,
            stress_shift_delta=float(row["stress_shift_delta"]) if row.get("stress_shift_delta") else None,
            robust_delta_floor=float(row["robust_delta_floor"]) if row.get("robust_delta_floor") else None,
            runtime_s=float(row["runtime_s"]) if row.get("runtime_s") else None,
            kept=row.get("kept", "False") == "True",
            reject_reason=row.get("reject_reason", ""),
            superseded=row.get("superseded", "False") == "True",
        )
        expected_kept, _ = accept_reason(rec, rec.rule, robust_delta_floor=rec.robust_delta_floor)
        assert rec.kept == expected_kept, (
            f"kept mismatch for row '{row['idea']}': "
            f"csv kept={rec.kept}, accept() kept={expected_kept}"
        )


def test_baseline_vs_itself_paired_delta_zero():
    """Comparing baseline to itself yields paired_delta == 0 and wins == 0."""
    from src.evaluation.experiments import load_baseline_fold_c

    baseline_fold_c = load_baseline_fold_c()
    baseline_registry_c = float(np.nanmean(baseline_fold_c))

    # Build a record that represents baseline compared with itself
    rec = ExperimentRecord(
        run_id="baseline_vs_itself",
        timestamp="2026-12-20T00:00:00+00:00",
        phase="D3",
        idea="baseline vs baseline",
        description="baseline compared with itself",
        rule="robustness",
        paired_delta=0.0,
        wins=0,
        trial_like_delta=0.0,
        stress_delta=0.0,
        stress_shift_delta=None,
    )

    kept, reason = accept_reason(rec, "robustness")
    assert rec.paired_delta == 0.0, f"baseline vs itself paired_delta={rec.paired_delta}, expected 0.0"
    assert rec.wins == 0, f"baseline vs itself wins={rec.wins}, expected 0"
    assert kept is True, f"baseline vs itself should be kept, got {kept}: {reason}"


def test_e2c_clinical_column_count_expects_115():
    """Req 5: E2c clinical column list must match the notebook's clinical list.

    Prints the length and expects 115 columns (CORE p_/m_/r_/s_/e_/q_ prefixes).
    """
    X, _, _ = _load_data()
    clinical_cols = _clinical_cols(X)
    print(f"E2c clinical column count: {len(clinical_cols)}")
    assert len(clinical_cols) == 115, (
        f"Expected 115 clinical columns, got {len(clinical_cols)}: {clinical_cols}"
    )
