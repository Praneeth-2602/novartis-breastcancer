"""E1-E3 experiment runners for Phase 1.

Each runner loads the frozen training data, builds features, joins STUDYTYPE,
runs paired 10x5-fold CV through :func:`run_experiment`, and logs results to
``experiments/results.csv`` with the appropriate rule.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..data.load import (
    load_train,
    load_all_longitudinal,
    STUDYTYPE_COL,
    TARGET_TIME,
    TARGET_EVENT,
    ID_COL,
)
from ..features.baseline import build_features, usable_columns, feature_groups
from ..features.engineer import TypeRankNorm, RankNormModel
from ..models.cox_ridge import CoxRidge
from ..models.xgb_cox import XGBCox
from ..models.martingale import ETMart
from ..models.ensemble import RankEnsemble, BlendModel, rank01
from .harness import run_experiment, _split_trial_like
from ..utils import EXPERIMENTS_DIR
import hashlib
import json


def _load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load train data, build features, join STUDYTYPE column.

    Returns (X, y, event) where X includes a STUDYTYPE column used only for
    TypeRankNorm grouping (never passed to the base model as a feature).
    """
    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    st = train.set_index(ID_COL)[STUDYTYPE_COL].reindex(F.index)
    F[STUDYTYPE_COL] = st.values
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values
    return F, y, event


def load_baseline_fold_c() -> np.ndarray:
    """Load baseline fold C-index matrix from frozen OOF predictions.

    Reads ``experiments/baseline/oof_rank_ensemble.npy`` (shape: n_train x n_repeats)
    and ``experiments/baseline/folds.parquet`` (columns: USUBJID, repeat, fold),
    then computes Harrell's C-index per (repeat, fold) on the held-out samples
    using their OOF risk scores.

    Returns
    -------
    np.ndarray of shape (n_repeats, n_folds)
        fold_c[repeat, fold] — baseline C-index per fold per repeat.
    """
    from .harness import c_index

    oof_path = EXPERIMENTS_DIR / "baseline" / "oof_rank_ensemble.npy"
    folds_path = EXPERIMENTS_DIR / "baseline" / "folds.parquet"

    oof = np.load(oof_path)  # (n_train, n_repeats)
    folds_df = pd.read_parquet(folds_path)

    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values

    usubj_to_row = {usubj: i for i, usubj in enumerate(F.index)}

    n_repeats = 10
    n_folds = 5
    fold_c = np.full((n_repeats, n_folds), np.nan)

    for repeat in range(n_repeats):
        for fold in range(n_folds):
            mask = (folds_df["repeat"] == repeat) & (folds_df["fold"] == fold)
            test_usubjs = folds_df.loc[mask, "USUBJID"].values
            rows = [usubj_to_row[u] for u in test_usubjs]
            oof_preds = oof[rows, repeat]
            y_test = y[rows]
            e_test = event[rows]
            fold_c[repeat, fold] = c_index(y_test, oof_preds, e_test)

    return fold_c


_ENSEMBLE_BASELINE_CACHE: Optional[dict] = None
_ENSEMBLE_BASELINE_PATH = EXPERIMENTS_DIR / "baseline" / "ensemble_scores.json"


def _pooled_per_repeat_from_oof() -> float:
    """Compute pooled-per-repeat registry C-index from stored baseline OOF.

    For each repeat, pools all 5 fold test sets (concatenated predictions,
    targets, and events), computes Harrell's C on the pooled repeat data,
    then averages across the 10 repeats.
    """
    from .harness import c_index

    oof_path = EXPERIMENTS_DIR / "baseline" / "oof_rank_ensemble.npy"
    folds_path = EXPERIMENTS_DIR / "baseline" / "folds.parquet"

    oof = np.load(oof_path)  # (n_train, n_repeats)
    folds_df = pd.read_parquet(folds_path)

    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values

    usubj_to_row = {usubj: i for i, usubj in enumerate(F.index)}

    pooled_cs = []
    for repeat in range(10):
        mask = folds_df["repeat"] == repeat
        test_usubjs = folds_df.loc[mask, "USUBJID"].values
        rows = [usubj_to_row[u] for u in test_usubjs]
        y_rep = y[rows]
        pred_rep = oof[rows, repeat]
        e_rep = event[rows]
        usable = e_rep >= 0
        if usable.any():
            pooled_cs.append(c_index(y_rep[usable], pred_rep[usable], e_rep[usable]))
        else:
            pooled_cs.append(c_index(y_rep, pred_rep))
    return float(np.nanmean(pooled_cs))


def _pooled_per_repeat_from_oof_e2c() -> float:
    """Compute pooled-per-repeat registry C-index from stored E2c OOF.

    Same pooling logic as _pooled_per_repeat_from_oof but using
    experiments/e2c/oof_rank_ensemble.npy (shape: n_train x 10 repeats).
    """
    from .harness import c_index

    oof_path = EXPERIMENTS_DIR / "e2c" / "oof_rank_ensemble.npy"
    folds_path = EXPERIMENTS_DIR / "baseline" / "folds.parquet"

    oof = np.load(oof_path)  # (n_train, n_repeats)
    folds_df = pd.read_parquet(folds_path)

    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values

    usubj_to_row = {usubj: i for i, usubj in enumerate(F.index)}

    pooled_cs = []
    for repeat in range(10):
        mask = folds_df["repeat"] == repeat
        test_usubjs = folds_df.loc[mask, "USUBJID"].values
        rows = [usubj_to_row[u] for u in test_usubjs]
        y_rep = y[rows]
        pred_rep = oof[rows, repeat]
        e_rep = event[rows]
        usable = e_rep >= 0
        if usable.any():
            pooled_cs.append(c_index(y_rep[usable], pred_rep[usable], e_rep[usable]))
        else:
            pooled_cs.append(c_index(y_rep, pred_rep))
    return float(np.nanmean(pooled_cs))


def _pooled_per_repeat_from_oof_e2d(combined_oof: np.ndarray) -> float:
    """Compute pooled-per-repeat registry C-index from combined baseline+E2c OOF.

    ``combined_oof`` has shape (n_train, n_repeats). Same pooling logic as
    _pooled_per_repeat_from_oof.
    """
    from .harness import c_index

    folds_path = EXPERIMENTS_DIR / "baseline" / "folds.parquet"
    folds_df = pd.read_parquet(folds_path)

    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values

    usubj_to_row = {usubj: i for i, usubj in enumerate(F.index)}

    pooled_cs = []
    for repeat in range(10):
        mask = folds_df["repeat"] == repeat
        test_usubjs = folds_df.loc[mask, "USUBJID"].values
        rows = [usubj_to_row[u] for u in test_usubjs]
        y_rep = y[rows]
        pred_rep = combined_oof[rows, repeat]
        e_rep = event[rows]
        usable = e_rep >= 0
        if usable.any():
            pooled_cs.append(c_index(y_rep[usable], pred_rep[usable], e_rep[usable]))
        else:
            pooled_cs.append(c_index(y_rep, pred_rep))
    return float(np.nanmean(pooled_cs))


def _bootstrap_ci_patient_level(baseline_oof: np.ndarray, e2c_oof: np.ndarray,
                                 y: np.ndarray, event: np.ndarray,
                                 subset_mask: np.ndarray = None,
                                 n_bootstraps: int = 2000, seed: int = 42,
                                 ci: float = 0.95) -> tuple[float, float]:
    """Patient-level bootstrap 95% CI for E2c-vs-baseline delta on pooled OOF.

    For each bootstrap resample of patients:
      - For each repeat, compute Harrell's C-index on the resampled patients
        using that repeat's OOF predictions.
      - Average the C-index across repeats for baseline and E2c.
      - Compute the delta.

    If subset_mask is provided, only patients in the subset are resampled
    (used for trial_like_delta). Returns the (lo, hi) quantiles of the
    bootstrap delta distribution at the given confidence level.
    """
    from .harness import c_index

    rng = np.random.default_rng(seed)
    n = len(y)

    if subset_mask is not None:
        sub_idx = np.where(subset_mask)[0]
        n_sub = len(sub_idx)
        baseline_oof_sub = baseline_oof[sub_idx]
        e2c_oof_sub = e2c_oof[sub_idx]
        y_sub = y[sub_idx]
        event_sub = event[sub_idx]
    else:
        n_sub = n
        baseline_oof_sub = baseline_oof
        e2c_oof_sub = e2c_oof
        y_sub = y
        event_sub = event

    n_repeats = baseline_oof_sub.shape[1]
    deltas = []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n_sub, size=n_sub)
        y_rep = y_sub[idx]
        e_rep = event_sub[idx]

        b_cs = []
        e_cs = []
        for r in range(n_repeats):
            b_pred = baseline_oof_sub[idx, r]
            e_pred = e2c_oof_sub[idx, r]
            b_cs.append(c_index(y_rep, b_pred, e_rep))
            e_cs.append(c_index(y_rep, e_pred, e_rep))

        b_c = float(np.nanmean(b_cs))
        e_c = float(np.nanmean(e_cs))
        deltas.append(e_c - b_c)

    alpha = (1 - ci) / 2
    lo = float(np.quantile(deltas, alpha))
    hi = float(np.quantile(deltas, 1 - alpha))
    return lo, hi


def _compute_ensemble_baseline_scores() -> dict:
    """Compute the frozen ensemble's trial_like_c, stress_c, stress_shift_c once.

    Runs RankEnsemble (CoxRidge + XGBCox + ETMart, rank-averaged) through the
    same paired 10x5-fold CV harness, re-predicting with the same perturbations
    and seeds (jitter seed 0 for stress; shift 0.1 for stress-shift). Stores
    the reference scores in experiments/baseline/ensemble_scores.json so every
    experiment uses identical baseline deltas.
    """
    global _ENSEMBLE_BASELINE_CACHE
    if _ENSEMBLE_BASELINE_CACHE is not None:
        return _ENSEMBLE_BASELINE_CACHE

    # Try loading from disk first
    if _ENSEMBLE_BASELINE_PATH.exists():
        with _ENSEMBLE_BASELINE_PATH.open() as fh:
            data = json.load(fh)
        _ENSEMBLE_BASELINE_CACHE = data
        return data

    fold_c = load_baseline_fold_c()
    registry_c = float(np.nanmean(fold_c))

    # Pooled-per-repeat registry C from stored OOF (Req 1)
    pooled_per_repeat_registry_c = _pooled_per_repeat_from_oof()

    X, y, event = _load_data()

    def factory():
        return RankEnsemble([
            lambda: CoxRidge(l2=0.05),
            lambda: XGBCox(),
            lambda: ETMart(),
        ])

    result = run_experiment(
        idea="Ensemble baseline (reference for E1-E3)",
        change="Rank-averaged CoxRidge + XGBCox + ETMart on full feature set",
        X=X,
        y=y,
        event=event,
        model_factory=factory,
        rule="performance",
        check_cols=False,
        path="experiments/results.csv",
    )

    data = {
        "registry_c": registry_c,
        "registry_c_sd": float(np.nanstd([fr.registry_c for fr in result.fold_results], ddof=1)) if result.fold_results else None,
        "pooled_per_repeat_registry_c": pooled_per_repeat_registry_c,
        "trial_like_c": result.mean_trial_like_c,
        "stress_c": result.mean_stress_c,
        "stress_shift_c": result.mean_stress_shift_c,
        "spearman_clean_shifted": result.mean_spearman_clean_shifted,
        "cols_used": result.mean_cols_used,
        "n_pairs": len(result.fold_results),
        "fold_c": fold_c.tolist(),
        "config_hash": _config_hash(
            "Ensemble baseline (reference for E1-E3)",
            "Rank-averaged CoxRidge + XGBCox + ETMart on full feature set",
            "performance",
        ),
    }
    _ENSEMBLE_BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _ENSEMBLE_BASELINE_PATH.open("w") as fh:
        json.dump(data, fh, indent=2)

    _ENSEMBLE_BASELINE_CACHE = data
    return data


def _config_hash(idea: str, change: str, rule: str,
                 robust_delta_floor: Optional[float] = None) -> str:
    """Stable hash of the experiment configuration for reproducibility."""
    cfg = f"{idea}|{change}|{rule}|{robust_delta_floor}"
    return hashlib.sha256(cfg.encode()).hexdigest()[:16]


def _bootstrap_ci(values: list[float], n_bootstraps: int = 2000,
                  seed: int = 42, ci: float = 0.95) -> tuple[float, float]:
    """Bootstrap confidence interval (resample patients) for a list of values.

    Resamples the input values with replacement ``n_bootstraps`` times,
    computes the mean of each resample, and returns the (lo, hi) quantiles
    of the bootstrap distribution at the given confidence level.
    """
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    boot_means = []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        boot_means.append(float(np.mean(values[idx])))
    alpha = (1 - ci) / 2
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1 - alpha))
    return lo, hi


def load_baseline_scores() -> dict:
    """Load baseline reference scores for E1-E3 experiments.

    Uses the frozen ensemble's trial_like_c, stress_c, stress_shift_c computed
    once and stored in experiments/baseline/ensemble_scores.json. The CoxRidge
    reference is removed — all deltas are now vs the rank-averaged ensemble.
    """
    data = _compute_ensemble_baseline_scores()
    if "fold_c" in data and not isinstance(data["fold_c"], np.ndarray):
        data["fold_c"] = np.array(data["fold_c"])
    return data


def _long_cols(cols: list[str]) -> list[str]:
    """Longitudinal summary column names (v_, e_, g_, q_ prefixes)."""
    return [c for c in cols if c[:2] in ("v_", "e_", "g_", "q_")]


def _clinical_cols(X: pd.DataFrame) -> list[str]:
    """Clinical (type-1) columns: CORE columns with p_/m_/r_/s_/e_/q_ prefixes.

    CORE = usable columns excluding schedule (n_) and sparse blocks.
    Matches the notebook's clinical list definition.
    """
    keep = usable_columns(X)
    G = feature_groups(keep)
    CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    return [c for c in CORE if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]


def _clinical_cols_p_only(cols: list[str]) -> list[str]:
    """Old p_-only clinical column list (E2b variant)."""
    return [c for c in cols if c.startswith("p_")]


class TypeRankNormEnsemble:
    """Wrap RankEnsemble with TypeRankNorm preprocessing inside CV folds.

    Fit: fit TypeRankNorm on X_train (using STUDYTYPE column for grouping),
         transform X_train, drop STUDYTYPE, fit each member.
    Predict: transform X with TypeRankNorm, drop STUDYTYPE,
             predict with each member, rank-average.

    STUDYTYPE is used only for grouping in TypeRankNorm and is never
    passed to the base models as a feature.
    """

    def __init__(self, member_factories: list, rank_cols=None, **trn_kw):
        self.member_factories = member_factories
        self.rank_cols = rank_cols  # None = all eligible numeric columns
        self.trn_kw = trn_kw
        self.trn: Optional[TypeRankNorm] = None
        self.members: list = []

    def fit(self, X, T, E=None, event=None):
        if E is None and event is not None:
            E = event
        if E is None:
            raise ValueError("TypeRankNormEnsemble.fit requires E (event)")
        if "STUDYTYPE" not in X.columns:
            self.members = [f().fit(X, T, E) for f in self.member_factories]
            return self
        studytype = X["STUDYTYPE"]
        self.trn = TypeRankNorm(**self.trn_kw)
        self.trn.fit(X, studytype)

        Xt = X.copy()
        if self.rank_cols is not None:
            cols = [c for c in self.rank_cols if c in self.trn._continuous_cols]
            self.trn._continuous_cols = cols

        Xt = self.trn.transform(Xt, studytype)
        if "STUDYTYPE" in Xt.columns:
            Xt = Xt.drop(columns=["STUDYTYPE"])

        self.members = [f().fit(Xt, T, E) for f in self.member_factories]
        return self

    def predict(self, X):
        if not self.members:
            raise ValueError("Model not fitted")
        if self.trn is None or "STUDYTYPE" not in X.columns:
            from src.models.ensemble import rank01
            P = np.column_stack([rank01(m.predict(X)) for m in self.members])
            return P.mean(axis=1)
        studytype = X["STUDYTYPE"]
        Xt = X.copy()
        if self.rank_cols is not None:
            cols = [c for c in self.rank_cols if c in self.trn._continuous_cols]
            self.trn._continuous_cols = cols
        Xt = self.trn.transform(Xt, studytype)
        if "STUDYTYPE" in Xt.columns:
            Xt = Xt.drop(columns=["STUDYTYPE"])
        from src.models.ensemble import rank01
        P = np.column_stack([rank01(m.predict(Xt)) for m in self.members])
        return P.mean(axis=1)


def _load_monotone_constraints(path: str = "configs/monotone.yaml") -> dict[str, int]:
    """Load monotone constraints from YAML, excluding unverified columns."""
    import yaml

    from ..utils import PROJECT_ROOT

    yaml_path = PROJECT_ROOT / path
    if not yaml_path.exists():
        return {}
    with yaml_path.open() as fh:
        cfg = yaml.safe_load(fh)
    constraints: dict[str, int] = {}
    for entry in cfg.get("constraints", []):
        direction = entry.get("direction")
        if direction in (1, -1, "1", "-1"):
            constraints[entry["feature"]] = int(direction)
    return constraints


def compute_per_column_rank_change(X: pd.DataFrame, studytype: pd.Series, jitter: float = 0.05) -> dict[str, float]:
    """Compute per-column rank-change fraction under Gaussian jitter.

    For each numeric column, compute percentile rank within each STUDYTYPE group
    on raw values, then add jitter and re-compute ranks. Returns the fraction
    of values whose rank changed for each column.
    """
    X = X.copy()
    X["_st"] = np.asarray(studytype)

    numeric_cols = [c for c in X.select_dtypes(include="number").columns if c != "_st"]
    rng = np.random.default_rng(0)
    results: dict[str, float] = {}

    for col in numeric_cols:
        col_changes: list[float] = []
        for st in X["_st"].unique():
            mask = X["_st"] == st
            vals = X.loc[mask, col].dropna()
            if len(vals) < 2:
                continue
            ranks_before = vals.rank(method="average", pct=True).to_numpy()
            jittered = vals.to_numpy() * (1 + jitter * rng.standard_normal(vals.shape))
            ranks_after = pd.Series(jittered).rank(method="average", pct=True).to_numpy()
            changed = ranks_before != ranks_after
            col_changes.append(float(changed.mean()))
        results[col] = float(np.mean(col_changes)) if col_changes else 0.0

    return results


def get_restricted_rank_cols(X: pd.DataFrame, min_unique: int = 20, max_mode_share: float = 0.50) -> list[str]:
    """Return columns eligible for rank normalization: >= min_unique unique values
    and mode share < max_mode_share."""
    eligible: list[str] = []
    for col in X.select_dtypes(include="number").columns:
        if X[col].nunique(dropna=True) < min_unique:
            continue
        vc = X[col].value_counts(normalize=True, dropna=True)
        mode_share = float(vc.iloc[0]) if len(vc) > 0 else 1.0
        if mode_share >= max_mode_share:
            continue
        eligible.append(col)
    return eligible


def _print_result(result, label: str) -> None:
    """Print one experiment result row."""
    print(f"{label}:")
    print(f"  registry_c={result.mean_registry_c:.4f}")
    if result.registry_c_sd is not None:
        print(f"  registry_c_sd={result.registry_c_sd:.4f}")
    if result.paired_delta_mean is not None:
        print(f"  paired_delta={result.paired_delta_mean:+.4f}")
    if result.paired_delta_se is not None:
        print(f"  paired_delta_se={result.paired_delta_se:.4f}")
    if result.wins_out_of_folds is not None:
        print(f"  wins={result.wins_out_of_folds}")
    if result.n_pairs is not None:
        print(f"  n_pairs={result.n_pairs}")
    if result.mean_trial_like_c is not None:
        print(f"  trial_like_c={result.mean_trial_like_c:.4f}")
    if result.mean_stress_c is not None:
        print(f"  stress_c={result.mean_stress_c:.4f}")
    print(f"  kept={result.kept}")


def run_e1a(
    baseline_scores: Optional[dict] = None,
    path: str = "experiments/results.csv",
):
    """E1a: TypeRankNorm on all eligible numeric columns.

    Rule: robustness. Applies per-STUDYTYPE rank-normalization to every
    numeric column with more than 3 unique values inside each CV fold.

    Uses the actual ensemble members (CoxRidge, XGBCox, ETMart), each wrapped
    with TypeRankNorm, rank-averaged as in the baseline. Also logs a same-model
    no-TypeRankNorm control (ensemble without TypeRankNorm).
    """
    X, y, event = _load_data()

    member_factories = [
        lambda: CoxRidge(l2=0.05),
        lambda: XGBCox(),
        lambda: ETMart(),
    ]

    def factory():
        return TypeRankNormEnsemble(member_factories, rank_cols=None)

    # Same-model no-TypeRankNorm control: ensemble without TypeRankNorm.
    def control_factory():
        return RankEnsemble(member_factories)

    if baseline_scores is None:
        baseline_scores = load_baseline_scores()
    baseline_fold_c = baseline_scores["fold_c"]
    baseline_registry_c = baseline_scores["registry_c"]

    result = run_experiment(
        idea="E1a: TypeRankNorm on all eligible numeric columns (ensemble)",
        change="Per-STUDYTYPE rank-normalization of all eligible numeric columns on ensemble members",
        X=X,
        y=y,
        event=event,
        model_factory=factory,
        rule="robustness",
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )

    # Log the no-TypeRankNorm control
    run_experiment(
        idea="E1a control: ensemble without TypeRankNorm (same-model control)",
        change="Rank-averaged ensemble (CoxRidge + XGBCox + ETMart), no TypeRankNorm",
        X=X,
        y=y,
        event=event,
        model_factory=control_factory,
        rule="performance",
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )

    print(f"E1a: registry_c={result.mean_registry_c:.4f}")
    print(f"E1a: pooled_per_repeat_registry_c={result.pooled_per_repeat_registry_c:.4f}")
    print(f"E1a: paired_delta={result.paired_delta_mean:+.4f}")
    if result.paired_delta_se is not None:
        print(f"E1a: paired_delta_se={result.paired_delta_se:.4f}")
    print(f"E1a: wins={result.wins_out_of_folds}")
    print(f"E1a: n_pairs={result.n_pairs}")
    print(f"E1a: registry_c_sd={result.registry_c_sd:.4f}" if result.registry_c_sd is not None else "E1a: registry_c_sd=None")
    print(f"E1a: kept={result.kept}")
    print(f"E1a: trial_like_c={result.mean_trial_like_c}")
    print(f"E1a: trial_like_delta={result.mean_trial_like_c - baseline_scores.get('trial_like_c'):+.4f}" if result.mean_trial_like_c is not None and baseline_scores.get('trial_like_c') is not None else "E1a: trial_like_delta=None")
    print(f"E1a: stress_c={result.mean_stress_c}")
    print(f"E1a: stress_delta={result.mean_stress_c - baseline_scores.get('stress_c'):+.4f}" if result.mean_stress_c is not None and baseline_scores.get('stress_c') is not None else "E1a: stress_delta=None")
    print(f"E1a: stress_shift_c={result.mean_stress_shift_c}")
    print(f"E1a: stress_shift_delta={result.mean_stress_shift_c - baseline_scores.get('stress_shift_c'):+.4f}" if result.mean_stress_shift_c is not None and baseline_scores.get('stress_shift_c') is not None else "E1a: stress_shift_delta=None")
    print(f"E1a: spearman(clean, shifted)={result.mean_spearman_clean_shifted}" if result.mean_spearman_clean_shifted is not None else "E1a: spearman=None")
    print(f"E1a: cols_used={result.mean_cols_used}" if result.mean_cols_used is not None else "E1a: cols_used=None")

    # Requirement 2: print exact columns transformed per variant with per-member details
    study_type = X["STUDYTYPE"] if "STUDYTYPE" in X.columns else None
    if study_type is not None:
        # Columns that TypeRankNorm would apply to (all eligible numeric)
        trn = TypeRankNorm()
        trn.fit(X, study_type)
        all_rank_cols = list(trn._continuous_cols)
        print(f"\nE1a: TypeRankNorm columns (all eligible numeric, {len(all_rank_cols)} of {len(X.select_dtypes(include='number').columns)} numeric):")
        for i, col in enumerate(all_rank_cols):
            print(f"  {i+1:3d}. {col}")
        print(f"  Per-member detail: TypeRankNorm applied to all {len(all_rank_cols)} columns above, then each member fit on transformed data:")
        print(f"    - CoxRidge(l2=0.05): TypeRankNorm on {len(all_rank_cols)} columns → fit on transformed X")
        print(f"    - XGBCox: TypeRankNorm on {len(all_rank_cols)} columns → fit on transformed X")
        print(f"    - ETMart: TypeRankNorm on {len(all_rank_cols)} columns → fit on transformed X")

        rank_changes = compute_per_column_rank_change(X, study_type, jitter=0.05)
        top_changes = sorted(rank_changes.items(), key=lambda kv: kv[1], reverse=True)[:10]
        print("\nE1a: Top 10 columns by rank-change fraction under jitter (0.05):")
        for col, frac in top_changes:
            print(f"  {col}: {frac:.4f}")

        restricted_cols = get_restricted_rank_cols(X, min_unique=20, max_mode_share=0.50)
        print(f"\nE1a: Restricted TypeRankNorm columns (>=20 uniq, mode share <50%): {len(restricted_cols)} of {len(X.select_dtypes(include='number').columns)} numeric columns")
    else:
        print("\nE1a: STUDYTYPE column not found — skipping per-column rank-change analysis")

    return result


def run_e1b(
    baseline_scores: Optional[dict] = None,
    path: str = "experiments/results.csv",
):
    """E1b: TypeRankNorm on longitudinal summary columns only.

    Rule: robustness. Applies per-STUDYTYPE rank-normalization only to the
    longitudinal summary columns (v_, e_, g_, q_ prefixes from ``_long_summary``).

    Uses the actual ensemble members (CoxRidge, XGBCox, ETMart), each wrapped
    with TypeRankNorm on longitudinal columns only, rank-averaged as in the
    baseline. Also logs a same-model no-TypeRankNorm control.
    """
    X, y, event = _load_data()
    long_cols = _long_cols(X.columns.tolist())

    member_factories = [
        lambda: CoxRidge(l2=0.05),
        lambda: XGBCox(),
        lambda: ETMart(),
    ]

    def factory():
        return TypeRankNormEnsemble(member_factories, rank_cols=long_cols)

    # Same-model no-TypeRankNorm control
    def control_factory():
        return RankEnsemble(member_factories)

    if baseline_scores is None:
        baseline_scores = load_baseline_scores()
    baseline_fold_c = baseline_scores["fold_c"]
    baseline_registry_c = baseline_scores["registry_c"]

    result = run_experiment(
        idea="E1b: TypeRankNorm on longitudinal summary columns only (ensemble)",
        change="Per-STUDYTYPE rank-normalization of longitudinal summary columns (v_, e_, g_, q_) on ensemble members",
        X=X,
        y=y,
        event=event,
        model_factory=factory,
        rule="robustness",
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )

    # Log the no-TypeRankNorm control
    run_experiment(
        idea="E1b control: ensemble without TypeRankNorm (same-model control)",
        change="Rank-averaged ensemble (CoxRidge + XGBCox + ETMart), no TypeRankNorm",
        X=X,
        y=y,
        event=event,
        model_factory=control_factory,
        rule="performance",
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )

    print(f"E1b: registry_c={result.mean_registry_c:.4f}")
    print(f"E1b: pooled_per_repeat_registry_c={result.pooled_per_repeat_registry_c:.4f}")
    print(f"E1b: paired_delta={result.paired_delta_mean:+.4f}")
    if result.paired_delta_se is not None:
        print(f"E1b: paired_delta_se={result.paired_delta_se:.4f}")
    print(f"E1b: wins={result.wins_out_of_folds}")
    print(f"E1b: n_pairs={result.n_pairs}")
    print(f"E1b: registry_c_sd={result.registry_c_sd:.4f}" if result.registry_c_sd is not None else "E1b: registry_c_sd=None")
    print(f"E1b: kept={result.kept}")
    print(f"E1b: trial_like_c={result.mean_trial_like_c}")
    print(f"E1b: trial_like_delta={result.mean_trial_like_c - baseline_scores.get('trial_like_c'):+.4f}" if result.mean_trial_like_c is not None and baseline_scores.get('trial_like_c') is not None else "E1b: trial_like_delta=None")
    print(f"E1b: stress_c={result.mean_stress_c}")
    print(f"E1b: stress_delta={result.mean_stress_c - baseline_scores.get('stress_c'):+.4f}" if result.mean_stress_c is not None and baseline_scores.get('stress_c') is not None else "E1b: stress_delta=None")
    print(f"E1b: stress_shift_c={result.mean_stress_shift_c}")
    print(f"E1b: stress_shift_delta={result.mean_stress_shift_c - baseline_scores.get('stress_shift_c'):+.4f}" if result.mean_stress_shift_c is not None and baseline_scores.get('stress_shift_c') is not None else "E1b: stress_shift_delta=None")
    print(f"E1b: spearman(clean, shifted)={result.mean_spearman_clean_shifted}" if result.mean_spearman_clean_shifted is not None else "E1b: spearman=None")
    print(f"E1b: cols_used={result.mean_cols_used}" if result.mean_cols_used is not None else "E1b: cols_used=None")

    # Requirement 2: print exact columns transformed per variant with per-member details
    study_type = X["STUDYTYPE"] if "STUDYTYPE" in X.columns else None
    if study_type is not None:
        long_cols = _long_cols(X.columns.tolist())
        trn = TypeRankNorm()
        trn.fit(X, study_type)
        long_rank_cols = [c for c in long_cols if c in trn._continuous_cols]
        print(f"\nE1b: TypeRankNorm columns (longitudinal summary, {len(long_rank_cols)} of {len(long_cols)} longitudinal):")
        for i, col in enumerate(long_rank_cols):
            print(f"  {i+1:3d}. {col}")
        skipped = [c for c in long_cols if c not in trn._continuous_cols]
        if skipped:
            print(f"  Skipped (not continuous / <=3 uniq): {skipped}")
        print(f"  Per-member detail: TypeRankNorm applied to {len(long_rank_cols)} longitudinal columns above, then each member fit on transformed data:")
        print(f"    - CoxRidge(l2=0.05): TypeRankNorm on {len(long_rank_cols)} columns → fit on transformed X")
        print(f"    - XGBCox: TypeRankNorm on {len(long_rank_cols)} columns → fit on transformed X")
        print(f"    - ETMart: TypeRankNorm on {len(long_rank_cols)} columns → fit on transformed X")
    else:
        print("\nE1b: STUDYTYPE column not found — skipping per-column analysis")

    return result


def run_e2(
    baseline_scores: Optional[dict] = None,
    path: str = "experiments/results.csv",
):
    """E2: Routing by STUDYTYPE — Type 1 branch.

    Rule: robustness with registry tolerance widened to paired_delta >= -0.010.
    Type 2 branch = full baseline ensemble (unchanged, equals baseline on registry C
    since all registry rows are type 2).
    Type 1 branch = XGB Cox on clinical columns only with monotone constraints
    from configs/monotone.yaml.

    Evaluates the Type 1 branch through the same CV and compares against baseline.
    """
    X, y, event = _load_data()
    clinical_cols = _clinical_cols(X)
    p_only_cols = _clinical_cols_p_only(X.columns.tolist())

    print(f"E2 column count: CORE-based clinical = {len(clinical_cols)} columns")
    print(f"E2b column count: p_-only clinical = {len(p_only_cols)} columns")
    print(f"E2 vs E2b column count differ: {len(clinical_cols) != len(p_only_cols)}")
    only_in_core = sorted(set(clinical_cols) - set(p_only_cols))
    only_in_p_only = sorted(set(p_only_cols) - set(clinical_cols))
    if only_in_core:
        print(f"In CORE-based but not p-only ({len(only_in_core)}): {only_in_core[:10]}...")
    if only_in_p_only:
        print(f"In p-only but not CORE-based ({len(only_in_p_only)}): {only_in_p_only}")

    monotone = _load_monotone_constraints()

    def factory():
        return XGBCox(
            cols=clinical_cols,
            monotone_constraints=monotone,
            rounds=300,
        )

    if baseline_scores is None:
        baseline_scores = load_baseline_scores()
    baseline_fold_c = baseline_scores["fold_c"]
    baseline_registry_c = baseline_scores["registry_c"]

    result = run_experiment(
        idea="E2: Routing by STUDYTYPE — Type 1 branch (XGB Cox on clinical columns)",
        change="XGB Cox on clinical columns only with monotone constraints",
        X=X,
        y=y,
        event=event,
        model_factory=factory,
        rule="robustness",
        robust_delta_floor=-0.010,
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )
    _print_full_result("E2", result, baseline_scores)
    return result


def _print_full_result(label: str, result, baseline_scores: dict) -> None:
    """Print full experiment result including all deltas vs baseline."""
    print(f"{label}: registry_c={result.mean_registry_c:.4f}")
    print(f"{label}: pooled_per_repeat_registry_c={result.pooled_per_repeat_registry_c:.4f}")
    print(f"{label}: paired_delta={result.paired_delta_mean:+.4f}")
    if result.paired_delta_se is not None:
        print(f"{label}: paired_delta_se={result.paired_delta_se:.4f}")
    print(f"{label}: wins={result.wins_out_of_folds}")
    print(f"{label}: n_pairs={result.n_pairs}")
    print(f"{label}: registry_c_sd={result.registry_c_sd:.4f}" if result.registry_c_sd is not None else f"{label}: registry_c_sd=None")
    print(f"{label}: kept={result.kept}")
    tl = result.mean_trial_like_c
    print(f"{label}: trial_like_c={tl}" if tl is not None else f"{label}: trial_like_c=None")
    if tl is not None and baseline_scores.get('trial_like_c') is not None:
        print(f"{label}: trial_like_delta={tl - baseline_scores['trial_like_c']:+.4f}")
    sc = result.mean_stress_c
    print(f"{label}: stress_c={sc}" if sc is not None else f"{label}: stress_c=None")
    if sc is not None and baseline_scores.get('stress_c') is not None:
        print(f"{label}: stress_delta={sc - baseline_scores['stress_c']:+.4f}")
    ssc = result.mean_stress_shift_c
    print(f"{label}: stress_shift_c={ssc}" if ssc is not None else f"{label}: stress_shift_c=None")
    if ssc is not None and baseline_scores.get('stress_shift_c') is not None:
        print(f"{label}: stress_shift_delta={ssc - baseline_scores['stress_shift_c']:+.4f}")
    print(f"{label}: spearman(clean, shifted)={result.mean_spearman_clean_shifted}" if result.mean_spearman_clean_shifted is not None else f"{label}: spearman=None")
    print(f"{label}: cols_used={result.mean_cols_used}" if result.mean_cols_used is not None else f"{label}: cols_used=None")


def run_e2b(
    baseline_scores: Optional[dict] = None,
    path: str = "experiments/results.csv",
):
    """E2b: Routing by STUDYTYPE — Type 1 branch (p_-only clinical columns).

    Same as E2 but uses the old p_-only clinical column list instead of
    the CORE-based definition. Kept for comparison with E2.
    """
    X, y, event = _load_data()
    clinical_cols = _clinical_cols(X)
    p_only_cols = _clinical_cols_p_only(X.columns.tolist())

    print(f"E2b column count: p_-only clinical = {len(p_only_cols)} columns")
    print(f"E2 column count: CORE-based clinical = {len(clinical_cols)} columns")
    print(f"E2 vs E2b column count differ: {len(clinical_cols) != len(p_only_cols)}")

    monotone = _load_monotone_constraints()

    def factory():
        return XGBCox(
            cols=p_only_cols,
            monotone_constraints=monotone,
            rounds=300,
        )

    if baseline_scores is None:
        baseline_scores = load_baseline_scores()
    baseline_fold_c = baseline_scores["fold_c"]
    baseline_registry_c = baseline_scores["registry_c"]

    result = run_experiment(
        idea="E2b: Routing by STUDYTYPE — Type 1 branch (XGB Cox on p_-only clinical columns)",
        change="XGB Cox on p_-only clinical columns with monotone constraints",
        X=X,
        y=y,
        event=event,
        model_factory=factory,
        rule="robustness",
        robust_delta_floor=-0.010,
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )
    _print_full_result("E2b", result, baseline_scores)
    return result


def run_e2c(
    baseline_scores: Optional[dict] = None,
    path: str = "experiments/results.csv",
):
    """E2c: Rank ensemble (CoxRidge + XGBCox + ETMart) on clinical columns only.

    Rule: robustness. Uses only the notebook's clinical columns — CORE columns
    with p_/m_/r_/s_/e_/q_ prefixes (same as ``_clinical_cols``). All three
    ensemble members are rank-averaged on the clinical-only feature set.
    Evaluated through the same paired 10x5-fold CV harness against the frozen
    ensemble baseline.
    """
    X, y, event = _load_data()
    clinical_cols = _clinical_cols(X)

    print(f"E2c column count: clinical (CORE p_/m_/r_/s_/e_/q_) = {len(clinical_cols)} columns")

    # Req 2: trial-like n_rows and n_events
    tl_mask = _split_trial_like(X)
    n_rows_trial_like = int(tl_mask.sum())
    n_events_trial_like = int(event[tl_mask].sum()) if event is not None else None
    print(f"E2c trial-like subset: n_rows={n_rows_trial_like}, n_events={n_events_trial_like}")

    def factory():
        return RankEnsemble([
            lambda: CoxRidge(l2=0.05),
            lambda: XGBCox(),
            lambda: ETMart(),
        ])

    if baseline_scores is None:
        baseline_scores = load_baseline_scores()
    baseline_fold_c = baseline_scores["fold_c"]
    baseline_registry_c = baseline_scores["registry_c"]

    result = run_experiment(
        idea="E2c: Rank ensemble on clinical columns only (CORE p_/m_/r_/s_/e_/q_)",
        change="Rank-averaged CoxRidge + XGBCox + ETMart on clinical columns only",
        X=X[clinical_cols],
        y=y,
        event=event,
        model_factory=factory,
        rule="robustness",
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )

    # Req 1: save E2c OOF predictions for E2d
    _save_e2c_oof(X[clinical_cols], y, event, factory)

    # Req 2: bootstrap 95% CI for deltas
    baseline_oof = np.load(EXPERIMENTS_DIR / "baseline" / "oof_rank_ensemble.npy")
    e2c_oof = np.load(EXPERIMENTS_DIR / "e2c" / "oof_rank_ensemble.npy")
    _print_e2c_bootstrap_ci(
        result, baseline_scores,
        baseline_oof=baseline_oof, e2c_oof=e2c_oof, y=y, event=event,
        tl_mask=tl_mask,
    )

    _print_full_result("E2c", result, baseline_scores)
    print(f"E2c trial-like n_rows={n_rows_trial_like}, n_events={n_events_trial_like}")
    return result


def _save_e2c_oof(X: pd.DataFrame, y: np.ndarray, event: np.ndarray,
                  factory) -> None:
    """Save E2c OOF predictions for E2d rank-averaging (Req 1).

    Runs the same 10x5-fold CV (RepeatedKFold, seed 42) and stores per-fold
    test-set predictions in experiments/e2c/oof_rank_ensemble.npy
    (shape: n_train x 10 repeats).
    """
    from sklearn.model_selection import RepeatedKFold

    E2C_DIR = EXPERIMENTS_DIR / "e2c"
    E2C_DIR.mkdir(parents=True, exist_ok=True)

    rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
    n = len(X)
    oof = np.full((n, 10), np.nan)

    for repeat_idx, (train_idx, test_idx) in enumerate(rkf.split(X)):
        repeat = repeat_idx // 5  # 0..9
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        e_train, e_test = event[train_idx], event[test_idx]

        model = factory()
        fit_params = {}
        if e_train is not None:
            fit_params = {"E": e_train}
        try:
            model.fit(X_train, y_train, **fit_params)
        except TypeError:
            model.fit(X_train, y_train)

        if hasattr(model, "predict_proba"):
            y_pred = model.predict_proba(X_test)[:, 1]
        else:
            y_pred = model.predict(X_test)

        oof[test_idx, repeat] = y_pred

    np.save(E2C_DIR / "oof_rank_ensemble.npy", oof)
    print(f"E2c OOF saved to {E2C_DIR / 'oof_rank_ensemble.npy'} (shape={oof.shape})")


def _print_e2c_bootstrap_ci(result, baseline_scores: dict,
                             baseline_oof: np.ndarray = None,
                             e2c_oof: np.ndarray = None,
                             y: np.ndarray = None,
                             event: np.ndarray = None,
                             tl_mask: np.ndarray = None) -> None:
    """Print bootstrap 95% CI for E2c deltas (Req 2).

    Prints fold-level bootstrap (resampling the 50 fold deltas) and, when
    pooled OOF arrays are provided, patient-level bootstrap on pooled OOF
    (resampling patients with replacement, computing C-index per repeat then
    averaging across repeats).

    Patient-level CI is computed for registry_delta (all patients) and
    trial_like_delta (subset_mask applied). Stress / stress_shift deltas
    use fold-level bootstrap only — patient-level bootstrap would require
    OOF predictions stored under perturbation, which run_experiment does
    retain (perturbation is applied per-fold inside the CV loop).
    """
    tl_deltas: list[float] = []
    stress_deltas: list[float] = []
    stress_shift_deltas: list[float] = []

    b_tl = baseline_scores.get("trial_like_c")
    b_stress = baseline_scores.get("stress_c")
    b_shift = baseline_scores.get("stress_shift_c")

    for fr in result.fold_results:
        if fr.trial_like_c is not None and b_tl is not None:
            tl_deltas.append(fr.trial_like_c - b_tl)
        if fr.stress_c is not None and b_stress is not None:
            stress_deltas.append(fr.stress_c - b_stress)
        if fr.stress_shift_c is not None and b_shift is not None:
            stress_shift_deltas.append(fr.stress_shift_c - b_shift)

    if tl_deltas:
        lo, hi = _bootstrap_ci(tl_deltas)
        print(f"E2c trial_like_delta bootstrap 95% CI (fold-level, n=50): [{lo:+.4f}, {hi:+.4f}]")
    if stress_deltas:
        lo, hi = _bootstrap_ci(stress_deltas)
        print(f"E2c stress_delta bootstrap 95% CI (fold-level, n=50): [{lo:+.4f}, {hi:+.4f}]")
    if stress_shift_deltas:
        lo, hi = _bootstrap_ci(stress_shift_deltas)
        print(f"E2c stress_shift_delta bootstrap 95% CI (fold-level, n=50): [{lo:+.4f}, {hi:+.4f}]")

    # Patient-level bootstrap on pooled OOF.
    if baseline_oof is not None and e2c_oof is not None and y is not None and event is not None:
        # Registry delta: all patients
        lo, hi = _bootstrap_ci_patient_level(baseline_oof, e2c_oof, y, event)
        print(f"E2c registry_delta bootstrap 95% CI (patient-level, pooled OOF, n={len(y)}): [{lo:+.4f}, {hi:+.4f}]")

        # Trial-like delta: subset of patients
        if tl_mask is not None:
            n_tl = int(tl_mask.sum())
            if n_tl > 1:
                lo, hi = _bootstrap_ci_patient_level(
                    baseline_oof, e2c_oof, y, event, subset_mask=tl_mask)
                print(f"E2c trial_like_delta bootstrap 95% CI (patient-level, pooled OOF, n={n_tl}): [{lo:+.4f}, {hi:+.4f}]")


class _CombinedOOPredictor:
    """Predictor that returns stored combined OOF predictions by row position.

    Used by E2d to evaluate rank-averaged baseline+E2c OOF through
    run_experiment(). Since the predictions are pre-computed OOF values,
    fit() is a no-op and predict() looks up stored predictions by row index.
    """

    def __init__(self, combined_oof: np.ndarray):
        # combined_oof: (n_train, n_repeats); use mean across repeats as the
        # single prediction per row.
        self.row_preds = np.nanmean(combined_oof, axis=1)

    def fit(self, X, y, E=None, **kwargs):
        return self

    def predict(self, X):
        positions = X.index.values if hasattr(X, "index") else np.arange(len(X))
        return self.row_preds[positions]


def run_e2d(
    baseline_scores: Optional[dict] = None,
    path: str = "experiments/results.csv",
):
    """E2d: BlendModel — per-STUDYTYPE rank average of [baseline rank ensemble, E2c clinical-only rank ensemble].

    Req 1: Replaces stored-OOF lookup (_CombinedOOPredictor) with real BlendModel
    that fits both rank ensembles inside each CV fold and predicts via
    per-STUDYTYPE rank averaging, so stress/stress-shift perturbations actually
    affect predictions.

    Loads baseline OOF and E2c OOF for reference computations
    (combined_registry_c exact from OOF, pooled-per-repeat from OOF), but
    evaluates through run_experiment() with BlendModel doing real refit-and-predict.
    Also reports the performance-rule decision.
    """
    from .harness import c_index

    X, y, event = _load_data()
    clinical_cols = _clinical_cols(X)

    # Reference: combined OOF exact computation from stored OOF files
    baseline_oof_path = EXPERIMENTS_DIR / "baseline" / "oof_rank_ensemble.npy"
    baseline_oof = np.load(baseline_oof_path)  # (n_train, 10)

    e2c_oof_path = EXPERIMENTS_DIR / "e2c" / "oof_rank_ensemble.npy"
    if not e2c_oof_path.exists():
        raise FileNotFoundError(
            f"E2c OOF not found at {e2c_oof_path}. Run run_e2c() first."
        )
    e2c_oof = np.load(e2c_oof_path)  # (n_train, 10)

    if baseline_oof.shape != e2c_oof.shape:
        raise ValueError(
            f"OOF shape mismatch: baseline {baseline_oof.shape} vs E2c {e2c_oof.shape}"
        )

    # Rank-average patient-level (per-repeat column ranks averaged)
    baseline_ranks = np.apply_along_axis(rank01, 0, baseline_oof)
    e2c_ranks = np.apply_along_axis(rank01, 0, e2c_oof)
    combined_oof = (baseline_ranks + e2c_ranks) / 2

    # Compute combined fold_c matrix from combined OOF (exact)
    folds_path = EXPERIMENTS_DIR / "baseline" / "folds.parquet"
    folds_df = pd.read_parquet(folds_path)

    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    y_full = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values
    event_full = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values

    usubj_to_row = {usubj: i for i, usubj in enumerate(F.index)}

    n_repeats = 10
    n_folds = 5
    combined_fold_c = np.full((n_repeats, n_folds), np.nan)

    for repeat in range(n_repeats):
        for fold in range(n_folds):
            mask = (folds_df["repeat"] == repeat) & (folds_df["fold"] == fold)
            test_usubjs = folds_df.loc[mask, "USUBJID"].values
            rows = [usubj_to_row[u] for u in test_usubjs]
            combined_preds = combined_oof[rows, repeat]
            y_test = y_full[rows]
            e_test = event_full[rows]
            combined_fold_c[repeat, fold] = c_index(y_test, combined_preds, e_test)

    combined_registry_c = float(np.nanmean(combined_fold_c))

    # Pooled-per-repeat registry C from stored combined OOF (Req 2)
    pooled_per_repeat_combined_oof = _pooled_per_repeat_from_oof_e2d(combined_oof)

    # Pooled-per-repeat registry C from stored E2c OOF (Req 2)
    pooled_per_repeat_e2c_oof = _pooled_per_repeat_from_oof_e2c()

    # BlendModel factory: real refit-and-predict inside each CV fold
    def baseline_factory():
        return RankEnsemble([
            lambda: CoxRidge(l2=0.05),
            lambda: XGBCox(),
            lambda: ETMart(),
        ])

    def e2c_factory():
        return RankEnsemble([
            lambda: CoxRidge(l2=0.05),
            lambda: XGBCox(),
            lambda: ETMart(),
        ])

    def blend_factory():
        return BlendModel(baseline_factory, e2c_factory, clinical_cols)

    if baseline_scores is None:
        baseline_scores = load_baseline_scores()
    baseline_registry_c = baseline_scores["registry_c"]
    baseline_fold_c = baseline_scores["fold_c"]

    result = run_experiment(
        idea="E2d: BlendModel — per-STUDYTYPE rank average of baseline + E2c",
        change="Per-STUDYTYPE rank average of baseline rank ensemble (full features) and E2c rank ensemble (clinical columns)",
        X=X,
        y=y,
        event=event,
        model_factory=blend_factory,
        rule="robustness",
        baseline_registry_c=baseline_registry_c,
        baseline_trial_like_c=baseline_scores.get("trial_like_c"),
        baseline_stress_c=baseline_scores.get("stress_c"),
        baseline_stress_shift_c=baseline_scores.get("stress_shift_c"),
        baseline_fold_c=baseline_fold_c,
        path=path,
    )

    # Pooled-per-repeat registry C from BlendModel run_experiment result
    pooled_per_repeat_blend = result.pooled_per_repeat_registry_c

    # Performance-rule decision
    paired_delta = result.paired_delta_mean
    wins = result.wins_out_of_folds
    tl = result.mean_trial_like_c
    sc = result.mean_stress_c
    ssc = result.mean_stress_shift_c

    b_tl = baseline_scores.get("trial_like_c")
    b_sc = baseline_scores.get("stress_c")
    b_ssc = baseline_scores.get("stress_shift_c")

    tl_delta = (tl - b_tl) if (tl is not None and b_tl is not None) else None
    stress_delta = (sc - b_sc) if (sc is not None and b_sc is not None) else None
    stress_shift_delta = (ssc - b_ssc) if (ssc is not None and b_ssc is not None) else None

    tol = 0.002
    no_harm = (
        (tl_delta is None or tl_delta >= -tol)
        and (stress_delta is None or stress_delta >= -tol)
        and (stress_shift_delta is None or stress_shift_delta >= -tol)
    )
    performance_pass = (
        paired_delta is not None and paired_delta >= 0.002
        and wins is not None and wins >= 30
        and no_harm
    )
    robustness_pass = result.kept

    # Bootstrap CI for E2d deltas from per-fold delta vectors (Req 2).
    # Each delta type uses its own per-fold delta vector; report n.
    b_tl = baseline_scores.get("trial_like_c")
    b_sc = baseline_scores.get("stress_c")
    b_ssc = baseline_scores.get("stress_shift_c")

    tl_deltas = [fr.trial_like_c - b_tl
                 for fr in result.fold_results
                 if fr.trial_like_c is not None and b_tl is not None]
    stress_deltas = [fr.stress_c - b_sc
                     for fr in result.fold_results
                     if fr.stress_c is not None and b_sc is not None]
    stress_shift_deltas = [fr.stress_shift_c - b_ssc
                           for fr in result.fold_results
                           if fr.stress_shift_c is not None and b_ssc is not None]

    if tl_deltas:
        lo, hi = _bootstrap_ci(tl_deltas)
        print(f"E2d trial_like_delta bootstrap 95% CI (fold-level, n={len(tl_deltas)}): [{lo:+.4f}, {hi:+.4f}]")
    if stress_deltas:
        lo, hi = _bootstrap_ci(stress_deltas)
        print(f"E2d stress_delta bootstrap 95% CI (fold-level, n={len(stress_deltas)}): [{lo:+.4f}, {hi:+.4f}]")
    if stress_shift_deltas:
        lo, hi = _bootstrap_ci(stress_shift_deltas)
        print(f"E2d stress_shift_delta bootstrap 95% CI (fold-level, n={len(stress_shift_deltas)}): [{lo:+.4f}, {hi:+.4f}]")

    print(f"E2d: registry_c={result.mean_registry_c:.4f}")
    print(f"E2d: pooled_per_repeat_registry_c (BlendModel)={pooled_per_repeat_blend:.4f}")
    print(f"E2d: pooled_per_repeat_registry_c (E2c OOF)={pooled_per_repeat_e2c_oof:.4f}")
    print(f"E2d: pooled_per_repeat_registry_c (combined OOF)={pooled_per_repeat_combined_oof:.4f}")
    print(f"E2d: combined_registry_c (exact from OOF)={combined_registry_c:.4f}")
    if paired_delta is not None:
        print(f"E2d: paired_delta={paired_delta:+.4f}")
    if result.paired_delta_se is not None:
        print(f"E2d: paired_delta_se={result.paired_delta_se:.4f}")
    if wins is not None:
        print(f"E2d: wins={wins}/50")
    print(f"E2d: kept={result.kept}")
    print(f"E2d: Robustness rule: {'PASS' if robustness_pass else 'FAIL'}")
    print(f"E2d: Performance rule: {'PASS' if performance_pass else 'FAIL'}")
    if paired_delta is not None and wins is not None:
        print(
            f"E2d: (paired_delta {paired_delta:+.4f} "
            f"{'>= 0.002' if paired_delta >= 0.002 else '< 0.002'}, "
            f"wins {wins} {'>= 30' if wins >= 30 else '< 30'})"
        )

    return result


def verify_clinical_lists(X: pd.DataFrame) -> None:
    """Print both clinical list definitions and their diff (test equality)."""
    core_cols = _clinical_cols(X)
    p_only_cols = _clinical_cols_p_only(X.columns.tolist())
    print(f"CORE-based clinical columns: {len(core_cols)}")
    print(f"P-only clinical columns: {len(p_only_cols)}")
    only_in_core = sorted(set(core_cols) - set(p_only_cols))
    only_in_p_only = sorted(set(p_only_cols) - set(core_cols))
    if only_in_core:
        print(f"In CORE but not p-only ({len(only_in_core)}): {only_in_core}")
    if only_in_p_only:
        print(f"In p-only but not CORE ({len(only_in_p_only)}): {only_in_p_only}")
    if not only_in_core and not only_in_p_only:
        print("Lists are identical.")


def run_baseline(
    path: str = "experiments/results.csv",
) -> dict:
    """Run the baseline Cox Ridge model to obtain reference scores.

    Returns a dict with registry_c, trial_like_c, stress_c for use as
    baseline_scores in E1/E2/E3 runners.
    """
    X, y, event = _load_data()

    def factory():
        return CoxRidge(l2=0.05)

    result = run_experiment(
        idea="Baseline Cox Ridge (reference for E1-E3)",
        change="Cox Ridge on full baseline feature set",
        X=X,
        y=y,
        event=event,
        model_factory=factory,
        rule="performance",
        path=path,
    )

    return {
        "registry_c": result.mean_registry_c,
        "trial_like_c": result.mean_trial_like_c,
        "stress_c": result.mean_stress_c,
    }
