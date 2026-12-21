"""Tests comparing project C-index implementations against lifelines.

Verifies that c_index (harness) and cindex (cindex module) match
lifelines.utils.concordance_index on toy survival data.
"""

import numpy as np
import pytest
from lifelines.utils import concordance_index as lifelines_ci

from src.evaluation.cindex import cindex
from src.evaluation.harness import c_index


def _toy_data(n: int = 100, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate toy survival data: times, events, risk scores."""
    rng = np.random.default_rng(seed)
    times = rng.exponential(scale=50, size=n)
    events = rng.choice([0, 1], size=n, p=[0.3, 0.7])
    risk = rng.normal(size=n)
    return times, events, risk


def test_cindex_matches_lifelines():
    """cindex(time, event, risk) matches lifelines.utils.concordance_index(time, -risk, event)."""
    times, events, risk = _toy_data()
    project_c = cindex(times, events, risk)
    lifelines_c = lifelines_ci(times, -risk, events)
    assert project_c == pytest.approx(lifelines_c, abs=1e-10)


def test_c_index_matches_lifelines():
    """c_index(time, score, event) matches lifelines.utils.concordance_index(time, -score, event)."""
    times, events, risk = _toy_data()
    project_c = c_index(times, risk, events)
    lifelines_c = lifelines_ci(times, -risk, events)
    assert project_c == pytest.approx(lifelines_c, abs=1e-10)


def test_cindex_handles_all_censored():
    """cindex returns 0.5 when there are no events."""
    times = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    events = np.array([0, 0, 0, 0, 0])
    risk = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert cindex(times, events, risk) == 0.5


def test_cindex_handles_single_event():
    """cindex with one event computes correctly."""
    times = np.array([10.0, 20.0, 30.0])
    events = np.array([1, 0, 0])
    risk = np.array([1.0, 2.0, 3.0])
    project_c = cindex(times, events, risk)
    lifelines_c = lifelines_ci(times, -risk, events)
    assert project_c == pytest.approx(lifelines_c, abs=1e-10)


def test_cindex_monotone_invariance():
    """C-index is invariant to monotone transforms of risk scores."""
    times, events, risk = _toy_data()
    c1 = cindex(times, events, risk)
    c2 = cindex(times, events, np.exp(risk))  # monotone transform
    assert c1 == pytest.approx(c2, abs=1e-10)


# --- Duplicate-member guard tests ---


def test_duplicate_members_guard_no_duplicates():
    """check_duplicate_members passes when all pairs have Spearman < 0.999."""
    from src.evaluation.experiment_log import check_duplicate_members

    rng = np.random.default_rng(0)
    oof = {
        "member_a": rng.normal(size=100),
        "member_b": rng.normal(size=100) * 0.5 + 1.0,
        "member_c": rng.normal(size=100) * 2.0 - 3.0,
    }
    # Should not raise
    check_duplicate_members(oof)


def test_duplicate_members_guard_detects_duplicates():
    """check_duplicate_members raises ValueError when two members have Spearman >= 0.999."""
    from src.evaluation.experiment_log import check_duplicate_members

    base = np.random.default_rng(1).normal(size=100)
    oof = {
        "member_a": base + 0.001 * np.random.default_rng(2).normal(size=100),
        "member_b": base + 0.001 * np.random.default_rng(3).normal(size=100),
    }
    with pytest.raises(ValueError, match="Duplicate members detected"):
        check_duplicate_members(oof)


def test_duplicate_members_guard_length_mismatch():
    """check_duplicate_members raises ValueError on OOF length mismatch."""
    from src.evaluation.experiment_log import check_duplicate_members

    oof = {
        "member_a": np.zeros(100),
        "member_b": np.zeros(50),
    }
    with pytest.raises(ValueError, match="OOF length mismatch"):
        check_duplicate_members(oof)

