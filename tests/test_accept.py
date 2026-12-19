"""Tests for D4: Acceptance function accept(), kept, reject_reason."""

import pytest

from src.evaluation.experiment_log import accept, ExperimentRecord


def _row(**overrides):
    base = dict(
        run_id="r1",
        timestamp="2026-12-20T00:00:00+00:00",
        phase="D4",
        idea="test",
        description="desc",
        rule="performance",
        paired_delta=0.0,
        wins=0,
        n_pairs=50,
        trial_like_delta=0.0,
        stress_delta=0.0,
        stress_shift_delta=0.0,
    )
    base.update(overrides)
    return ExperimentRecord(**base)


def test_accept_performance_rule_passes():
    """performance rule: paired_delta >= 0.002, wins >= 30, no_harm → True."""
    assert accept(_row(rule="performance", paired_delta=0.003, wins=35,
                       trial_like_delta=0.001, stress_delta=0.001,
                       stress_shift_delta=0.001), "performance") is True


def test_accept_performance_rule_fails_low_delta():
    """performance rule fails when paired_delta < 0.002."""
    assert accept(_row(rule="performance", paired_delta=0.001, wins=35,
                       trial_like_delta=0.001, stress_delta=0.001,
                       stress_shift_delta=0.001), "performance") is False


def test_accept_performance_rule_fails_low_wins():
    """performance rule fails when wins < 30."""
    assert accept(_row(rule="performance", paired_delta=0.003, wins=25,
                       trial_like_delta=0.001, stress_delta=0.001,
                       stress_shift_delta=0.001), "performance") is False


def test_accept_performance_rule_fails_harm():
    """performance rule fails when no_harm is violated (trial_like_delta < -tol)."""
    assert accept(_row(rule="performance", paired_delta=0.003, wins=35,
                       trial_like_delta=-0.005, stress_delta=0.001,
                       stress_shift_delta=0.001), "performance") is False


def test_accept_performance_rule_stress_harm():
    """performance rule fails when stress_delta < -tol."""
    assert accept(_row(rule="performance", paired_delta=0.003, wins=35,
                       trial_like_delta=0.001, stress_delta=-0.005,
                       stress_shift_delta=0.001), "performance") is False


def test_accept_performance_rule_stress_shift_harm():
    """performance rule fails when stress_shift_delta < -tol."""
    assert accept(_row(rule="performance", paired_delta=0.003, wins=35,
                       trial_like_delta=0.001, stress_delta=0.001,
                       stress_shift_delta=-0.005), "performance") is False


def test_accept_performance_rule_boundary_delta():
    """paired_delta exactly 0.002 passes performance rule."""
    assert accept(_row(rule="performance", paired_delta=0.002, wins=30,
                       trial_like_delta=0.0, stress_delta=0.0,
                       stress_shift_delta=0.0), "performance") is True


def test_accept_performance_rule_boundary_wins():
    """wins exactly 30 passes performance rule."""
    assert accept(_row(rule="performance", paired_delta=0.002, wins=30,
                       trial_like_delta=0.0, stress_delta=0.0,
                       stress_shift_delta=0.0), "performance") is True


def test_accept_robustness_rule_passes():
    """robustness rule: paired_delta >= -0.003, helps, no_harm → True."""
    assert accept(_row(rule="robustness", paired_delta=-0.002, wins=20,
                       trial_like_delta=0.003, stress_delta=0.001,
                       stress_shift_delta=0.001), "robustness") is True


def test_accept_robustness_rule_passes_stress_helps():
    """robustness rule passes when stress_delta helps even if trial_like_delta doesn't."""
    assert accept(_row(rule="robustness", paired_delta=-0.002, wins=20,
                       trial_like_delta=0.001, stress_delta=0.003,
                       stress_shift_delta=0.001), "robustness") is True


def test_accept_robustness_rule_fails_no_help():
    """robustness rule fails when neither trial_like_delta nor stress_delta helps."""
    assert accept(_row(rule="robustness", paired_delta=-0.002, wins=20,
                       trial_like_delta=0.001, stress_delta=0.001,
                       stress_shift_delta=0.001), "robustness") is False


def test_accept_robustness_rule_fails_low_delta():
    """robustness rule fails when paired_delta < -0.003."""
    assert accept(_row(rule="robustness", paired_delta=-0.005, wins=20,
                       trial_like_delta=0.003, stress_delta=0.001,
                       stress_shift_delta=0.001), "robustness") is False


def test_accept_robustness_rule_harm():
    """robustness rule fails when no_harm is violated."""
    assert accept(_row(rule="robustness", paired_delta=-0.002, wins=20,
                       trial_like_delta=-0.005, stress_delta=0.001,
                       stress_shift_delta=0.001), "robustness") is False


def test_accept_robustness_rule_boundary_delta():
    """paired_delta exactly -0.003 passes robustness rule."""
    assert accept(_row(rule="robustness", paired_delta=-0.003, wins=20,
                       trial_like_delta=0.002, stress_delta=0.001,
                       stress_shift_delta=0.001), "robustness") is True


def test_accept_invalid_rule():
    """accept() raises ValueError for unknown rule."""
    with pytest.raises(ValueError):
        accept(_row(), "unknown")
