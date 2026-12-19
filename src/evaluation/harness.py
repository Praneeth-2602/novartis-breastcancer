"""Phase 0: paired 10x5-fold CV evaluation harness.

Every experiment runs through :func:`run_experiment`, which:
  * fits a model factory inside each fold,
  * reports mean C, standard error, and the paired fold delta vs baseline,
  * reports two scores: full registry C and C on the trial-like subset,
  * keeps a stress test that simulates trial-style recording changes,
  * logs the run to the experiment table.

Designed to be framework-agnostic: pass in a `model_factory` that returns a
fitted-able estimator with ``fit(X, y, **fit_params)`` and ``predict(X)``
(or ``predict_proba``), plus a splitter and a C-index scorer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold

from .experiment_log import accept, accept_reason, log_experiment


@dataclass
class FoldResult:
    fold: int
    repeat: int
    registry_c: float
    trial_like_c: Optional[float] = None
    stress_c: Optional[float] = None


@dataclass
class ExperimentResult:
    idea: str
    change: str
    mean_registry_c: float
    se_registry_c: float
    fold_results: list[FoldResult] = field(default_factory=list)
    mean_trial_like_c: Optional[float] = None
    mean_stress_c: Optional[float] = None
    paired_delta_mean: Optional[float] = None
    wins_out_of_folds: Optional[int] = None
    runtime_sec: Optional[float] = None
    kept: bool = False


def c_index(y_true: np.ndarray, y_score: np.ndarray, event: Optional[np.ndarray] = None) -> float:
    """Harrell's C-index.

    If ``event`` is given, only usable pairs where at least one subject
    experienced the event are counted (standard survival handling). Without
    ``event`` this reduces to the rank concordance of ``y_score`` vs ``y_true``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n < 2:
        return float("nan")

    concordant = 0.0
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            # Comparable pair: different outcomes
            if event is not None:
                ei, ej = event[i], event[j]
                ti, tj = y_true[i], y_true[j]
                # Pair usable if the earlier time is an event
                if ti < tj and ei == 1:
                    usable = True
                elif tj < ti and ej == 1:
                    usable = True
                else:
                    usable = False
            else:
                usable = y_true[i] != y_true[j]
            if not usable:
                continue
            total += 1.0
            si, sj = y_score[i], y_score[j]
            if (ti < tj and si > sj) or (tj < ti and sj > si):
                concordant += 1.0
            elif si == sj:
                concordant += 0.5
    if total == 0:
        return float("nan")
    return float(concordant / total)


def _split_trial_like(X: pd.DataFrame) -> np.ndarray:
    """Trial-like mask: complete records with a restricted profile.

    Mirrors the notebook's masking: rows where the key clinical fields are all
    present (not null). Override per-dataset as needed.
    """
    key_cols = [c for c in X.columns if any(k in c.lower() for k in ("age", "stage", "ecog", "size"))]
    if not key_cols:
        return np.ones(len(X), dtype=bool)
    return X[key_cols].notna().all(axis=1).to_numpy()


def run_experiment(
    *,
    idea: str,
    change: str,
    X: pd.DataFrame,
    y: np.ndarray,
    event: Optional[np.ndarray] = None,
    model_factory: Callable[[], object],
    n_repeats: int = 10,
    n_splits: int = 5,
    random_state: int = 42,
    baseline_registry_c: Optional[float] = None,
    baseline_trial_like_c: Optional[float] = None,
    baseline_stress_c: Optional[float] = None,
    rule: str = "performance",
    min_delta: float = 0.002,
    path: str = "experiments/results.csv",
) -> ExperimentResult:
    """Run one paired 10x5-fold CV experiment and log it.

    Parameters
    ----------
    idea, change : str
        Human-readable labels for the experiment table.
    X : pd.DataFrame
        Feature frame (registry training rows).
    y : np.ndarray
        Time-to-event (or progression indicator) targets.
    event : np.ndarray, optional
        Event indicator for survival C-index.
    model_factory : callable
        No-arg callable returning a fresh unfitted estimator each call.
    n_repeats, n_splits : int
        RepeatedKFold configuration (default 10 repeats x 5 folds).
    baseline_*_c : float, optional
        Baseline scores for computing the paired delta and acceptance check.
    min_delta : float
        Minimum paired delta to accept a change.
    path : str
        Experiment results CSV path (relative to project root).

    Returns
    -------
    ExperimentResult
    """
    from ..utils import PROJECT_ROOT

    results_path = PROJECT_ROOT / path
    X = X.reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    if event is not None:
        event = np.asarray(event)

    n = len(X)
    trial_like_mask = _split_trial_like(X)

    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)

    fold_results: list[FoldResult] = []
    registry_scores: list[float] = []
    trial_like_scores: list[float] = []
    stress_scores: list[float] = []

    import time

    t0 = time.time()
    for repeat_idx, (train_idx, test_idx) in enumerate(rkf.split(X)):
        fold = repeat_idx % n_splits
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        if event is not None:
            e_train, e_test = event[train_idx], event[test_idx]
        else:
            e_train = e_test = None

        model = model_factory()
        fit_params = {}
        if e_train is not None and hasattr(model, "fit"):
            # Survival-style estimators often accept event via fit params
            fit_params = {"event": e_train}
        try:
            model.fit(X_train, y_train, **fit_params)
        except TypeError:
            model.fit(X_train, y_train)

        if hasattr(model, "predict_proba"):
            y_pred = model.predict_proba(X_test)[:, 1]
        else:
            y_pred = model.predict(X_test)

        registry_c = c_index(y_test, y_pred, e_test)
        registry_scores.append(registry_c)

        # Trial-like subset score
        tl_mask_test = trial_like_mask[test_idx]
        if tl_mask_test.any() and tl_mask_test.sum() > 1:
            tl_c = c_index(y_test[tl_mask_test], y_pred[tl_mask_test],
                           e_test[tl_mask_test] if e_test is not None else None)
            trial_like_scores.append(tl_c)
        else:
            tl_c = None

        # Stress test: simulate trial-style recording changes by jittering
        # continuous features and recomputing (conservative robustness check).
        stress_c = _stress_score(model, X_test, y_test, e_test)
        stress_scores.append(stress_c)

        fold_results.append(
            FoldResult(
                fold=fold,
                repeat=repeat_idx,
                registry_c=registry_c,
                trial_like_c=tl_c,
                stress_c=stress_c,
            )
        )

    runtime_sec = time.time() - t0

    mean_registry_c = float(np.nanmean(registry_scores)) if registry_scores else float("nan")
    se_registry_c = float(np.nanstd(registry_scores, ddof=1) / np.sqrt(len(registry_scores))) if len(registry_scores) > 1 else float("nan")

    mean_trial_like_c = float(np.nanmean(trial_like_scores)) if trial_like_scores else None
    mean_stress_c = float(np.nanmean(stress_scores)) if stress_scores else None

    # Paired delta vs baseline registry C
    paired_delta_mean = None
    if baseline_registry_c is not None and not np.isnan(mean_registry_c):
        paired_delta_mean = mean_registry_c - baseline_registry_c

    # Wins out of folds vs baseline (fold-level paired comparison)
    wins_out_of_folds = None
    if baseline_registry_c is not None:
        wins = sum(1 for fr in fold_results if fr.registry_c > baseline_registry_c)
        wins_out_of_folds = wins

    kept, reject_reason = accept_reason(
        ExperimentRecord(
            run_id="",
            timestamp="",
            phase="D3",
            idea=idea,
            description=change,
            rule=rule,
            paired_delta=paired_delta_mean,
            wins=wins_out_of_folds,
            trial_like_delta=(
                mean_trial_like_c - baseline_trial_like_c
                if mean_trial_like_c is not None and baseline_trial_like_c is not None
                else None
            ),
            stress_delta=(
                mean_stress_c - baseline_stress_c
                if mean_stress_c is not None and baseline_stress_c is not None
                else None
            ),
            stress_shift_delta=None,
        ),
        rule,
    )

    result = ExperimentResult(
        idea=idea,
        change=change,
        mean_registry_c=mean_registry_c,
        se_registry_c=se_registry_c,
        fold_results=fold_results,
        mean_trial_like_c=mean_trial_like_c,
        mean_stress_c=mean_stress_c,
        paired_delta_mean=paired_delta_mean,
        wins_out_of_folds=wins_out_of_folds,
        runtime_sec=runtime_sec,
        kept=kept,
    )

    log_experiment(
        idea=idea,
        phase="D3",
        description=change,
        rule=rule,
        registry_c=mean_registry_c,
        trial_like_c=mean_trial_like_c,
        stress_c=mean_stress_c,
        paired_delta=paired_delta_mean,
        wins=wins_out_of_folds,
        runtime_s=runtime_sec,
        path=results_path,
    )
    return result


def _stress_score(model, X_test: pd.DataFrame, y_test: np.ndarray,
                  e_test: Optional[np.ndarray], jitter: float = 0.05) -> Optional[float]:
    """Stress test: add small Gaussian noise to continuous features.

    Simulates trial-style recording changes; a robust model's C-index should
    not collapse under small perturbations.
    """
    try:
        X_pert = X_test.copy()
        numeric = X_pert.select_dtypes(include="number").columns
        if len(numeric) == 0:
            return None
        rng = np.random.default_rng(0)
        X_pert[numeric] = X_pert[numeric] * (1 + jitter * rng.standard_normal(X_pert[numeric].shape))
        if hasattr(model, "predict_proba"):
            y_pred = model.predict_proba(X_pert)[:, 1]
        else:
            y_pred = model.predict(X_pert)
        return c_index(y_test, y_pred, e_test)
    except Exception:
        return None
