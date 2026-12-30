"""Final clinical ensemble benchmark (exact 50 frozen folds):
  - Gaussian-rank averaging: norm.ppf((rank - 0.5) / n)
  - CoxRidge(l2=1.0) (tuned L2 for shift robustness)
  - XGBCox (clinical 115 cols)
  - ETMart (clinical 115 cols)
  - PairRisk (pairwise logistic ranking, clinical 115 cols)
  - CatBoostMart (optional; active on Kaggle where catboost is installed)

Compares against E2c_repro_115 and Frozen_Baseline using unified fold-mean C,
trial fold-mean C, stress C, stress-shift C, paired SE, wins/50, and
patient-level bootstrap 95% CI (2000 resamples, seed 42).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy.stats import norm

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.load import load_train, load_all_longitudinal, ID_COL, TARGET_TIME, TARGET_EVENT
from src.features.baseline import build_features, usable_columns, feature_groups
from src.evaluation.harness import _split_trial_like, _stress_exclude_cols
from src.models.cox_ridge import CoxRidge
from src.models.xgb_cox import XGBCox
from src.models.martingale import ETMart
from src.models.ensemble import PairRisk, rank01


def gauss_rank(x) -> np.ndarray:
    """Probit / Gaussian rank transform: norm.ppf((rank - 0.5) / n)."""
    r = pd.Series(np.asarray(x, dtype=float)).rank(method="average").to_numpy(dtype=float)
    n = max(len(r), 1)
    u = np.clip((r - 0.5) / n, 1e-6, 1.0 - 1e-6)
    return norm.ppf(u)


def fast_c(y_true, y_score, event) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score) & np.isfinite(event)
    if mask.sum() < 2:
        return float("nan")
    return float(concordance_index(y_true[mask], -y_score[mask], event[mask]))


def get_clinical_cols(F: pd.DataFrame) -> list[str]:
    keep = usable_columns(F)
    G = feature_groups(keep)
    core = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    return [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]


def load_frozen_splits(F_index: pd.Index):
    folds_df = pd.read_parquet(ROOT / "experiments" / "baseline" / "folds.parquet")
    usubj_to_row = {u: i for i, u in enumerate(F_index)}
    all_idx = np.arange(len(F_index))
    splits = []
    for rep in range(10):
        for fold in range(5):
            mask = (folds_df["repeat"] == rep) & (folds_df["fold"] == fold)
            te = np.array([usubj_to_row[u] for u in folds_df.loc[mask, "USUBJID"].values], dtype=int)
            tr = np.setdiff1d(all_idx, te, assume_unique=True)
            splits.append((rep, fold, tr, te))
    return splits


def make_stress_views(X: pd.DataFrame, jitter: float = 0.05, shift: float = 0.1):
    perturb_cols = _stress_exclude_cols(X)
    X_jit = X.copy()
    rng = np.random.default_rng(0)
    if perturb_cols:
        X_jit[perturb_cols] = X_jit[perturb_cols] * (1.0 + jitter * rng.standard_normal(X_jit[perturb_cols].shape))
    X_sh = X.copy()
    if perturb_cols:
        X_sh[perturb_cols] = X_sh[perturb_cols] + shift
    return X_jit, X_sh


def fit_member(name, X, X_j, X_s, y, event, splits, factory):
    t0 = time.time()
    n = len(X)
    oof = np.full((n, 10), np.nan)
    oof_j = np.full((n, 10), np.nan)
    oof_s = np.full((n, 10), np.nan)
    fc = np.full(50, np.nan)
    for idx, (rep, fold, tr, te) in enumerate(splits):
        m = factory().fit(X.iloc[tr], y[tr], event[tr])
        p = np.asarray(m.predict(X.iloc[te]), dtype=float)
        oof[te, rep] = p
        oof_j[te, rep] = np.asarray(m.predict(X_j.iloc[te]), dtype=float)
        oof_s[te, rep] = np.asarray(m.predict(X_s.iloc[te]), dtype=float)
        fc[idx] = fast_c(y[te], p, event[te])
    dt = time.time() - t0
    print(f"  {name:16s}: fold_mean_C={np.nanmean(fc):.4f} ({dt:.1f}s / 50f, ~{dt/50:.2f}s/fit)")
    return {"name": name, "oof": oof, "oof_j": oof_j, "oof_s": oof_s, "runtime_50f_s": round(dt, 2)}


def blend(members: list[dict], y, event, trial_mask, splits, rank_fn):
    n = len(y)
    oof = np.full((n, 10), np.nan)
    fc = np.full(50, np.nan)
    tc = np.full(50, np.nan)
    sc = np.full(50, np.nan)
    shc = np.full(50, np.nan)
    for idx, (rep, fold, tr, te) in enumerate(splits):
        p = np.mean([rank_fn(m["oof"][te, rep]) for m in members], axis=0)
        pj = np.mean([rank_fn(m["oof_j"][te, rep]) for m in members], axis=0)
        ps = np.mean([rank_fn(m["oof_s"][te, rep]) for m in members], axis=0)
        oof[te, rep] = p
        fc[idx] = fast_c(y[te], p, event[te])
        sc[idx] = fast_c(y[te], pj, event[te])
        shc[idx] = fast_c(y[te], ps, event[te])
        tm = trial_mask[te]
        if tm.sum() >= 5 and event[te][tm].sum() >= 1:
            tc[idx] = fast_c(y[te][tm], p[tm], event[te][tm])
    return {
        "oof": oof, "fold_c": fc,
        "mean_fold_c": float(np.nanmean(fc)),
        "mean_trial_fold_c": float(np.nanmean(tc)),
        "mean_stress_c": float(np.nanmean(sc)),
        "mean_shift_c": float(np.nanmean(shc)),
        "runtime_50f_s": round(sum(m["runtime_50f_s"] for m in members), 2),
    }


def boot_ci(oof_a, oof_r, y, event, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    pa, pr = np.nanmean(oof_a, axis=1), np.nanmean(oof_r, axis=1)
    ds = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ii = rng.integers(0, n, size=n)
        ds[b] = fast_c(y[ii], pa[ii], event[ii]) - fast_c(y[ii], pr[ii], event[ii])
    lo, hi = np.nanpercentile(ds, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values.astype(float)
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values.astype(float)
    trial_mask = _split_trial_like(F)
    clin = get_clinical_cols(F)
    splits = load_frozen_splits(F.index)

    X = F[clin]
    Xj, Xs = make_stress_views(X)
    print(f"Benchmarking on exact 50 frozen folds (n={len(X)}, clin_cols={len(clin)})...")

    m = {
        "CoxRidge_0.05": fit_member("CoxRidge_0.05", X, Xj, Xs, y, event, splits, lambda: CoxRidge(l2=0.05)),
        "CoxRidge_1.0": fit_member("CoxRidge_1.0", X, Xj, Xs, y, event, splits, lambda: CoxRidge(l2=1.0)),
        "XGBCox": fit_member("XGBCox", X, Xj, Xs, y, event, splits, lambda: XGBCox()),
        "ETMart": fit_member("ETMart", X, Xj, Xs, y, event, splits, lambda: ETMart()),
        "PairRisk": fit_member("PairRisk", X, Xj, Xs, y, event, splits, lambda: PairRisk()),
    }

    base_oof = np.load(ROOT / "experiments" / "baseline" / "oof_rank_ensemble.npy")
    base_fc = np.array([fast_c(y[te], base_oof[te, rep], event[te]) for rep, _, _, te in splits])
    frozen_base = {"oof": base_oof, "fold_c": base_fc, "mean_fold_c": float(np.nanmean(base_fc))}

    e2c = blend([m["CoxRidge_0.05"], m["XGBCox"], m["ETMart"]], y, event, trial_mask, splits, rank01)
    e2c_g = blend([m["CoxRidge_0.05"], m["XGBCox"], m["ETMart"]], y, event, trial_mask, splits, gauss_rank)
    final_u = blend([m["CoxRidge_1.0"], m["XGBCox"], m["ETMart"], m["PairRisk"]], y, event, trial_mask, splits, rank01)
    final_g = blend([m["CoxRidge_1.0"], m["XGBCox"], m["ETMart"], m["PairRisk"]], y, event, trial_mask, splits, gauss_rank)

    print("\n=== FINAL CLINICAL ENSEMBLE COMPARISON (UNIFIED FOLD-MEAN C) ===")
    print(f"  Frozen_Baseline       : fold_mean_C={frozen_base['mean_fold_c']:.4f}")
    rows = []
    for nm, obj in [
        ("E2c_115_uniform (3)", e2c),
        ("E2c_115_gauss (3)", e2c_g),
        ("Final_115_uniform (4)", final_u),
        ("Final_115_gauss (4)", final_g),
    ]:
        d_e = obj["fold_c"] - e2c["fold_c"]
        d_b = obj["fold_c"] - frozen_base["fold_c"]
        se_e = float(np.nanstd(d_e, ddof=1) / np.sqrt(50))
        se_b = float(np.nanstd(d_b, ddof=1) / np.sqrt(50))
        ci_e = boot_ci(obj["oof"], e2c["oof"], y, event)
        ci_b = boot_ci(obj["oof"], frozen_base["oof"], y, event)
        print(
            f"  {nm:23s}: C={obj['mean_fold_c']:.4f} trial={obj['mean_trial_fold_c']:.4f} "
            f"stress={obj['mean_stress_c']:.4f} shift={obj['mean_shift_c']:.4f} | "
            f"vs E2c: {d_e.mean():+.4f}±{se_e:.4f} ({int((d_e>0).sum())}/50) CI={[round(x,4) for x in ci_e]} | "
            f"vs Base: {d_b.mean():+.4f}±{se_b:.4f} ({int((d_b>0).sum())}/50) CI={[round(x,4) for x in ci_b]}"
        )
        rows.append({
            "name": nm,
            "fold_mean_c": round(obj["mean_fold_c"], 5),
            "trial_fold_mean_c": round(obj["mean_trial_fold_c"], 5),
            "stress_c": round(obj["mean_stress_c"], 5),
            "shift_c": round(obj["mean_shift_c"], 5),
            "runtime_50f_s": obj["runtime_50f_s"],
            "vs_e2c": {"delta": round(float(d_e.mean()), 5), "se": round(se_e, 5), "wins": int((d_e > 0).sum()), "ci_95": [round(x, 5) for x in ci_e]},
            "vs_base": {"delta": round(float(d_b.mean()), 5), "se": round(se_b, 5), "wins": int((d_b > 0).sum()), "ci_95": [round(x, 5) for x in ci_b]},
        })

    out_p = ROOT / "experiments" / "final_clinical_gauss_results.json"
    out_p.write_text(json.dumps({"frozen_baseline_fold_mean_c": round(frozen_base["mean_fold_c"], 5), "results": rows}, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
