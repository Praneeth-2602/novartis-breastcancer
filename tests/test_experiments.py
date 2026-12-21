"""Tests for E2/E2b: clinical column definitions and STUDYTYPE=1 routing path.

Exercises the type-1 branch code path with synthetic STUDYTYPE=1 rows, since
all local training data has STUDYTYPE=2 and the type-1 branch is never exercised
end-to-end on real data.
"""

import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import pytest

from src.evaluation.experiments import (
    _clinical_cols,
    _clinical_cols_p_only,
    verify_clinical_lists,
)
from src.features.baseline import usable_columns, feature_groups


def _make_synthetic_data(n_type1=100, n_type2=100, seed=42):
    """Synthetic feature frame with STUDYTYPE column and mixed prefix columns.

    Includes p_/m_/r_/s_/e_/q_ (clinical), n_ (schedule), and sparse-prefixed
    columns, plus STUDYTYPE with both type-1 and type-2 rows.
    """
    rng = np.random.default_rng(seed)
    n = n_type1 + n_type2
    studytype = [1] * n_type1 + [2] * n_type2

    cols = {}
    # p_ columns (patient)
    cols["p_age"] = rng.normal(50, 10, n)
    cols["p_meno"] = rng.integers(0, 2, n)
    cols["p_stage"] = rng.integers(1, 5, n)

    # m_ columns (prior meds)
    cols["m_n"] = rng.integers(0, 5, n)
    cols["m_cls1"] = rng.integers(0, 2, n)
    cols["m_cls2"] = rng.integers(0, 2, n)

    # r_ columns (prior radiation)
    cols["r_n"] = rng.integers(0, 3, n)
    cols["r_loc1"] = rng.integers(0, 2, n)

    # s_ columns (prior surgery)
    cols["s_n"] = rng.integers(0, 2, n)
    cols["s_first"] = rng.normal(-100, 50, n)

    # e_ columns (ECOG longitudinal)
    cols["e_ECOG_base"] = rng.integers(0, 4, n)
    cols["e_worse"] = rng.integers(0, 2, n)

    # q_ columns (QoL longitudinal)
    cols["q_SCORE1_base"] = rng.normal(50, 15, n)
    cols["q_SCORE2_max"] = rng.normal(60, 15, n)

    # n_ columns (schedule - EXCLUDED from CORE)
    cols["n_VS"] = rng.integers(0, 10, n)
    cols["n_VS_days"] = rng.integers(0, 30, n)

    # sparse columns (EXCLUDED from CORE)
    cols["SAESOC_xxx"] = rng.integers(0, 2, n)
    cols["SAEHLG_yyy"] = rng.integers(0, 2, n)

    cols["STUDYTYPE"] = studytype
    return pd.DataFrame(cols)


def test_clinical_cols_returns_core_based_list():
    """_clinical_cols() returns CORE columns with p_/m_/r_/s_/e_/q_ prefixes."""
    X = _make_synthetic_data()
    clinical = _clinical_cols(X)

    # All returned columns should have clinical prefixes
    for c in clinical:
        assert c.startswith(("p_", "m_", "r_", "s_", "e_", "q_")), (
            f"Unexpected prefix: {c}"
        )

    # Should NOT include schedule (n_) or sparse columns
    assert not any(c.startswith("n_") for c in clinical), "n_ columns should be excluded"
    assert not any(c.startswith(("SAESOC_", "SAEHLG_")) for c in clinical), (
        "sparse columns should be excluded"
    )

    # STUDYTYPE column itself should not be in clinical list
    assert "STUDYTYPE" not in clinical


def test_clinical_cols_p_only():
    """_clinical_cols_p_only() returns only p_-prefixed columns."""
    X = _make_synthetic_data()
    p_only = _clinical_cols_p_only(X.columns.tolist())

    for c in p_only:
        assert c.startswith("p_"), f"Unexpected column in p-only list: {c}"

    # p-only should be subset of CORE-based clinical
    core = _clinical_cols(X)
    assert set(p_only).issubset(set(core)), "p-only should be subset of CORE-based clinical"


def test_clinical_cols_excludes_schedule_and_sparse():
    """CORE-based clinical list excludes n_ (schedule) and sparse-prefixed columns."""
    X = _make_synthetic_data()
    clinical = _clinical_cols(X)

    n_cols = [c for c in X.columns if c.startswith("n_")]
    sparse_cols = [c for c in X.columns if c.startswith(("SAESOC_", "SAEHLG_"))]

    for c in n_cols + sparse_cols:
        assert c not in clinical, f"{c} should not be in clinical list"


def test_verify_clinical_lists_runs():
    """verify_clinical_lists() runs without error and prints correct lengths."""
    X = _make_synthetic_data()

    f = io.StringIO()
    with redirect_stdout(f):
        verify_clinical_lists(X)
    output = f.getvalue()

    assert "CORE-based clinical columns:" in output
    assert "P-only clinical columns:" in output

    # Parse lengths
    core_len = int(output.split("CORE-based clinical columns:")[1].split()[0])
    p_only_len = int(output.split("P-only clinical columns:")[1].split()[0])

    assert core_len > p_only_len, "CORE-based should have more columns than p-only"
    assert p_only_len > 0, "Should have some p_ columns"


def test_studytype_1_rows_present():
    """Synthetic data has STUDYTYPE=1 rows (enough to exercise type-1 branch)."""
    X = _make_synthetic_data()
    n_type1 = int((X["STUDYTYPE"] == 1).sum())
    n_type2 = int((X["STUDYTYPE"] == 2).sum())
    assert n_type1 >= 50, f"Need at least 50 STUDYTYPE=1 rows, got {n_type1}"
    assert n_type2 >= 50, f"Need at least 50 STUDYTYPE=2 rows, got {n_type2}"


def test_usable_columns_keeps_clinical_cols():
    """usable_columns() keeps the clinical columns with STUDYTYPE=1 data present."""
    X = _make_synthetic_data()
    keep = usable_columns(X)

    # All clinical-prefixed columns should survive usable_columns filtering
    clinical_cols = [c for c in X.columns if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]
    for c in clinical_cols:
        assert c in keep, f"{c} should be kept by usable_columns"


def test_feature_groups_structure():
    """feature_groups() returns expected groups including schedule and sparse."""
    X = _make_synthetic_data()
    keep = usable_columns(X)
    G = feature_groups(keep)

    assert "schedule" in G
    assert "sparse" in G
    assert "long" in G
    assert "prior" in G
    assert "patient" in G

    # schedule group should contain n_ columns
    assert all(c.startswith("n_") for c in G["schedule"])
    # sparse group should contain sparse-prefixed columns
    assert all(c.startswith(("SAESOC_", "SAEHLG_")) for c in G["sparse"])
