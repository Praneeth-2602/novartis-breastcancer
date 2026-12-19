"""Tests for D2: Metrics module.

Verifies fold_c, registry_c, paired_delta, wins, trial_like_c,
stress_c, stress_shift_c computed against the frozen baseline store.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import BaselineMetrics

BASELINE_DIR = Path("experiments/baseline")


@pytest.fixture
def baseline_ctx():
    """Load baseline store + training context for metric computation."""
    import json

    folds = pd.read_parquet(BASELINE_DIR / "folds.parquet")
    with (BASELINE_DIR / "meta.json").open() as fh:
        meta = json.load(fh)

    from src.data import load
    train = load.load_train()
    T = train["PROGRESSDAY"].values.astype(float)
    E = train["PROGRESS"].values.astype(int)
    ids = train["USUBJID"].values

    from src.evaluation.folds import trial_like_mask
    from src.features.baseline import build_features, usable_columns, feature_groups
    tabs = load.load_all_longitudinal("train")
    F_all = build_features(train, tabs)
    keep = usable_columns(F_all)
    F = F_all[keep].reset_index(drop=True)
    tl_mask = trial_like_mask(F)

    baseline_oof = np.load(BASELINE_DIR / "oof_rank_ensemble.npy")

    return {
        "folds": folds,
        "T": T,
        "E": E,
        "ids": ids,
        "trial_like_mask": tl_mask,
        "F": F,
        "baseline_oof": baseline_oof,
        "meta": meta,
    }


def test_fold_c_shape_and_range(baseline_ctx):
    """fold_c has shape (10, 5) and values in [0, 1]."""
    calc = BaselineMetrics(
        baseline_ctx["folds"],
        baseline_ctx["T"],
        baseline_ctx["E"],
        baseline_ctx["trial_like_mask"],
        baseline_oof=baseline_ctx["baseline_oof"],
        ids=baseline_ctx["ids"],
    )
    result = calc.compute(baseline_ctx["baseline_oof"])
    fc = result["fold_c"]
    assert fc.shape == (10, 5), f"Expected (10, 5), got {fc.shape}"
    assert np.all((fc >= 0) & (fc <= 1)), "fold_c values must be in [0, 1]"


def test_baseline_self_comparison_gives_zero_delta(baseline_ctx):
    """Comparing baseline OOF to itself yields paired_delta = 0, wins = 0."""
    calc = BaselineMetrics(
        baseline_ctx["folds"],
        baseline_ctx["T"],
        baseline_ctx["E"],
        baseline_ctx["trial_like_mask"],
        baseline_oof=baseline_ctx["baseline_oof"],
        ids=baseline_ctx["ids"],
    )
    result = calc.compute(baseline_ctx["baseline_oof"])
    assert abs(result["paired_delta"]) < 1e-10
    assert result["wins"] == 0
    assert result["n_pairs"] == 50


def test_registry_c_matches_mean_of_fold_c(baseline_ctx):
    """registry_c equals mean of repeat-level C on full OOF vectors."""
    calc = BaselineMetrics(
        baseline_ctx["folds"],
        baseline_ctx["T"],
        baseline_ctx["E"],
        baseline_ctx["trial_like_mask"],
        baseline_oof=baseline_ctx["baseline_oof"],
        ids=baseline_ctx["ids"],
    )
    result = calc.compute(baseline_ctx["baseline_oof"])
    # registry_c should equal mean C on each repeat's full OOF vector
    n_train = len(baseline_ctx["T"])
    from src.evaluation.cindex import cindex
    repeat_cs = []
    for r in range(10):
        oof_r = baseline_ctx["baseline_oof"][:, r]
        repeat_cs.append(cindex(baseline_ctx["T"], baseline_ctx["E"], oof_r))
    assert abs(result["registry_c"] - np.mean(repeat_cs)) < 1e-6


def test_trial_like_c_has_row_and_event_counts(baseline_ctx):
    """trial_like_c result includes row count and event count."""
    calc = BaselineMetrics(
        baseline_ctx["folds"],
        baseline_ctx["T"],
        baseline_ctx["E"],
        baseline_ctx["trial_like_mask"],
        baseline_oof=baseline_ctx["baseline_oof"],
        ids=baseline_ctx["ids"],
    )
    result = calc.compute(baseline_ctx["baseline_oof"])
    assert "trial_like_rows" in result
    assert "trial_like_events" in result
    assert result["trial_like_rows"] > 0
    assert result["trial_like_events"] >= 0


def test_stress_metrics_computable(baseline_ctx):
    """stress_c and stress_shift_c can be computed with a model factory + F."""
    from src.models.cox_ridge import CoxRidge
    from src.features.baseline import feature_groups, usable_columns

    keep = usable_columns(baseline_ctx["F"])
    F = baseline_ctx["F"][keep].reset_index(drop=True)

    calc = BaselineMetrics(
        baseline_ctx["folds"],
        baseline_ctx["T"],
        baseline_ctx["E"],
        baseline_ctx["trial_like_mask"],
        baseline_oof=baseline_ctx["baseline_oof"],
        ids=baseline_ctx["ids"],
    )
    result = calc.compute(
        baseline_ctx["baseline_oof"],
        model_factory=lambda: CoxRidge(l2=1.0, cols=F.columns.tolist()),
        F=F,
    )
    assert "stress_c" in result
    assert "stress_shift_c" in result
    assert not np.isnan(result["stress_c"])
    assert not np.isnan(result["stress_shift_c"])
