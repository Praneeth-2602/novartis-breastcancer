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

from .experiment_log import ExperimentRecord, accept, accept_reason, log_experiment


def _config_hash(idea: str, change: str, rule: str,
                 robust_delta_floor: Optional[float] = None) -> str:
    """Stable hash of the experiment configuration for reproducibility."""
    import hashlib
    cfg = f"{idea}|{change}|{rule}|{robust_delta_floor}"
    return hashlib.sha256(cfg.encode()).hexdigest()[:16]


@dataclass
class FoldResult:
    fold: int
    repeat: int
    registry_c: float
    trial_like_c: Optional[float] = None
    stress_c: Optional[float] = None
    stress_shift_c: Optional[float] = None


@dataclass
class ExperimentResult:
    idea: str
    change: str
    mean_registry_c: float
    se_registry_c: float
    pooled_per_repeat_registry_c: float
    fold_results: list[FoldResult] = field(default_factory=list)
    mean_trial_like_c: Optional[float] = None
    mean_stress_c: Optional[float] = None
    mean_stress_shift_c: Optional[float] = None
    paired_delta_mean: Optional[float] = None
    paired_delta_se: Optional[float] = None
    wins_out_of_folds: Optional[int] = None
    n_pairs: Optional[int] = None
    registry_c_sd: Optional[float] = None
    mean_spearman_clean_shifted: Optional[float] = None
    mean_cols_used: Optional[float] = None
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
    baseline_stress_shift_c: Optional[float] = None,
    baseline_fold_c: Optional[np.ndarray] = None,
    rule: str = "performance",
    min_delta: float = 0.002,
    robust_delta_floor: Optional[float] = None,
    check_cols: bool = False,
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
    baseline_registry_c : float, optional
        Baseline mean registry C (scalar summary, kept for backwards compat).
    baseline_trial_like_c, baseline_stress_c, baseline_stress_shift_c : float, optional
        Baseline trial-like, stress, and stress-shift C for computing deltas.
    baseline_fold_c : np.ndarray, optional
        Baseline fold C-index matrix of shape (n_repeats, n_splits), loaded
        from the frozen OOF file. When provided, per-fold paired deltas are
        computed against the matching baseline fold (repeat, fold) instead of
        the scalar baseline mean, and paired_delta_se is the SE of those 50
        paired deltas.
    rule : str
        Acceptance rule: "performance" or "robustness".
    min_delta : float
        Minimum paired delta to accept a change.
    robust_delta_floor : float, optional
        Minimum paired_delta for robustness rule.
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
    stress_shift_scores: list[float] = []
    spearman_scores: list[float] = []
    cols_used_scores: list[float] = []
    repeat_predictions: dict[int, dict[str, list]] = {}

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
            # Survival-style estimators in this project accept E via fit params
            fit_params = {"E": e_train}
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

        # Stress-shift test: systematic feature shift (simulating trial-population
        # shift rather than random jitter). Do NOT move the stress perturbation
        # after TypeRankNorm — perturbation stays on raw features.
        stress_shift_c, spearman_rho, n_cols_used = _stress_shift_score(
            model, X_test, y_test, e_test, check_cols=check_cols
        )
        stress_shift_scores.append(stress_shift_c)
        spearman_scores.append(spearman_rho)
        cols_used_scores.append(n_cols_used)

        # Collect per-repeat predictions for pooled-per-repeat C-index.
        if repeat_idx not in repeat_predictions:
            repeat_predictions[repeat_idx] = {"y": [], "pred": [], "e": []}
        repeat_predictions[repeat_idx]["y"].append(y_test)
        repeat_predictions[repeat_idx]["pred"].append(y_pred)
        e_arr = e_test if e_test is not None else np.full_like(y_test, -1.0)
        repeat_predictions[repeat_idx]["e"].append(e_arr)

        fold_results.append(
            FoldResult(
                fold=fold,
                repeat=repeat_idx // n_splits,
                registry_c=registry_c,
                trial_like_c=tl_c,
                stress_c=stress_c,
                stress_shift_c=stress_shift_c,
            )
        )

    runtime_sec = time.time() - t0

    mean_registry_c = float(np.nanmean(registry_scores)) if registry_scores else float("nan")
    se_registry_c = float(np.nanstd(registry_scores, ddof=1) / np.sqrt(len(registry_scores))) if len(registry_scores) > 1 else float("nan")
    registry_c_sd = float(np.nanstd(registry_scores, ddof=1)) if len(registry_scores) > 1 else float("nan")

    mean_trial_like_c = float(np.nanmean(trial_like_scores)) if trial_like_scores else None
    mean_stress_c = float(np.nanmean(stress_scores)) if stress_scores else None
    mean_stress_shift_c = float(np.nanmean(stress_shift_scores)) if stress_shift_scores else None
    mean_spearman = None
    if spearman_scores:
        valid = [v for v in spearman_scores if v is not None]
        if valid:
            mean_spearman = float(np.nanmean(valid))
    mean_cols_used = None
    if cols_used_scores:
        valid = [v for v in cols_used_scores if v is not None]
        if valid:
            mean_cols_used = float(np.nanmean(valid))

    # Pooled-per-repeat registry C: pool all folds within each repeat, compute
    # C-index on the pooled data, then average across repeats.
    pooled_per_repeat_cs = []
    for repeat_idx in sorted(repeat_predictions):
        data = repeat_predictions[repeat_idx]
        y_all = np.concatenate(data["y"])
        pred_all = np.concatenate(data["pred"])
        e_all = np.concatenate(data["e"])
        mask = e_all >= 0
        if mask.any():
            pooled_per_repeat_cs.append(c_index(y_all[mask], pred_all[mask], e_all[mask]))
        else:
            pooled_per_repeat_cs.append(c_index(y_all, pred_all))
    pooled_per_repeat_registry_c = float(np.nanmean(pooled_per_repeat_cs)) if pooled_per_repeat_cs else float("nan")

    # Paired delta vs baseline registry C.
    # When baseline_fold_c is provided, compute per-repeat mean paired deltas
    # against the matching baseline fold (repeat, fold) and report
    # paired_delta_se = SD of the 10 repeat-means / sqrt(10).
    # Otherwise fall back to the scalar baseline_registry_c.
    paired_delta_mean = None
    paired_delta_se = None
    wins_out_of_folds = None

    if baseline_fold_c is not None:
        # Per-repeat mean paired deltas: experiment fold C minus baseline fold C
        repeat_deltas: dict[int, list[float]] = {}
        wins = 0
        for fr in fold_results:
            b = baseline_fold_c[fr.repeat, fr.fold]
            if not np.isnan(b):
                d = fr.registry_c - b
                repeat_deltas.setdefault(fr.repeat, []).append(d)
                if d > 0:
                    wins += 1
        if repeat_deltas:
            repeat_mean_deltas = [float(np.mean(deltas)) for deltas in repeat_deltas.values()]
            paired_delta_mean = float(np.mean(repeat_mean_deltas))
            if len(repeat_mean_deltas) > 1:
                paired_delta_se = float(np.std(repeat_mean_deltas, ddof=1) / np.sqrt(len(repeat_mean_deltas)))
            else:
                paired_delta_se = 0.0
            wins_out_of_folds = wins
    elif baseline_registry_c is not None:
        if not np.isnan(mean_registry_c):
            paired_delta_mean = mean_registry_c - baseline_registry_c
        wins = sum(1 for fr in fold_results if fr.registry_c > baseline_registry_c)
        wins_out_of_folds = wins

    # Deltas for acceptance check (also logged to CSV)
    trial_like_delta = (
        mean_trial_like_c - baseline_trial_like_c
        if mean_trial_like_c is not None and baseline_trial_like_c is not None
        else None
    )
    stress_delta = (
        mean_stress_c - baseline_stress_c
        if mean_stress_c is not None and baseline_stress_c is not None
        else None
    )
    stress_shift_delta = (
        mean_stress_shift_c - baseline_stress_shift_c
        if mean_stress_shift_c is not None and baseline_stress_shift_c is not None
        else None
    )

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
            trial_like_delta=trial_like_delta,
            stress_delta=stress_delta,
            stress_shift_delta=stress_shift_delta,
        ),
        rule,
        robust_delta_floor=robust_delta_floor,
    )

    result = ExperimentResult(
        idea=idea,
        change=change,
        mean_registry_c=mean_registry_c,
        se_registry_c=se_registry_c,
        pooled_per_repeat_registry_c=pooled_per_repeat_registry_c,
        fold_results=fold_results,
        mean_trial_like_c=mean_trial_like_c,
        mean_stress_c=mean_stress_c,
        mean_stress_shift_c=mean_stress_shift_c,
        paired_delta_mean=paired_delta_mean,
        paired_delta_se=paired_delta_se,
        wins_out_of_folds=wins_out_of_folds,
        n_pairs=len(fold_results),
        registry_c_sd=registry_c_sd,
        mean_spearman_clean_shifted=mean_spearman,
        mean_cols_used=mean_cols_used,
        runtime_sec=runtime_sec,
        kept=kept,
    )

    log_experiment(
        idea=idea,
        phase="D3",
        description=change,
        rule=rule,
        config_hash=_config_hash(idea, change, rule, robust_delta_floor),
        n_repeats=n_repeats,
        n_folds=n_splits,
        registry_c=mean_registry_c,
        registry_c_sd=registry_c_sd,
        pooled_per_repeat_registry_c=pooled_per_repeat_registry_c,
        paired_delta=paired_delta_mean,
        paired_delta_se=paired_delta_se,
        wins=wins_out_of_folds,
        n_pairs=len(fold_results),
        trial_like_c=mean_trial_like_c,
        trial_like_delta=trial_like_delta,
        stress_c=mean_stress_c,
        stress_delta=stress_delta,
        stress_shift_c=mean_stress_shift_c,
        stress_shift_delta=stress_shift_delta,
        runtime_s=runtime_sec,
        robust_delta_floor=robust_delta_floor,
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


def _stress_shift_score(model, X_test: pd.DataFrame, y_test: np.ndarray,
                        e_test: Optional[np.ndarray], shift: float = 0.1,
                        check_cols: bool = False) -> tuple[float, Optional[float], Optional[float]]:
    """Stress-shift test: apply a systematic shift to continuous features.

    Simulates trial-population distribution shift (registry vs trial) rather
    than random jitter. A robust model's C-index should not collapse under
    small systematic shifts. The perturbation stays on raw features — it is
    NOT moved after TypeRankNorm.

    Returns
    -------
    stress_shift_c : float
        C-index on shifted features.
    spearman_rho : float or None
        Spearman correlation between clean and shifted predictions.
    n_cols_used : float or None
        Number of shifted columns whose individual shift changes predictions.
        Only computed when check_cols=True (expensive: one predict per column).
    """
    from scipy.stats import spearmanr

    try:
        X_shifted = X_test.copy()
        numeric = X_shifted.select_dtypes(include="number").columns
        if len(numeric) == 0:
            return None, None, None

        # Clean predictions
        if hasattr(model, "predict_proba"):
            y_clean = model.predict_proba(X_test)[:, 1]
        else:
            y_clean = model.predict(X_test)

        # Shifted predictions (all numeric columns shifted)
        X_shifted[numeric] = X_shifted[numeric] + shift
        if hasattr(model, "predict_proba"):
            y_shifted = model.predict_proba(X_shifted)[:, 1]
        else:
            y_shifted = model.predict(X_shifted)

        stress_shift_c = c_index(y_test, y_shifted, e_test)

        # Spearman between clean and shifted predictions
        if len(y_clean) > 1 and np.std(y_clean) > 0 and np.std(y_shifted) > 0:
            spearman_rho = float(spearmanr(y_clean, y_shifted).statistic)
        else:
            spearman_rho = None

        # Count columns the model actually uses (expensive: one predict per column)
        n_cols_used = None
        if check_cols:
            n_cols_used = 0
            for col in numeric:
                X_col_shifted = X_test.copy()
                X_col_shifted[col] = X_col_shifted[col] + shift
                if hasattr(model, "predict_proba"):
                    y_col_shifted = model.predict_proba(X_col_shifted)[:, 1]
                else:
                    y_col_shifted = model.predict(X_col_shifted)
                if not np.allclose(y_clean, y_col_shifted, atol=1e-6):
                    n_cols_used += 1

        return stress_shift_c, spearman_rho, float(n_cols_used) if n_cols_used is not None else None
    except Exception:
        return None, None, None
