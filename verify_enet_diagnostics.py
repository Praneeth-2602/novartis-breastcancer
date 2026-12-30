"""Items 1-3: E2c_115+ENetCox, unified fold-mean registry C, and ENetCox diagnostics.

Evaluates on exact frozen folds from experiments/baseline/folds.parquet:
  - E2c_repro_115 (3 members, 115 cols)
  - E2c_115+ENetCox (4 members, 115 cols)
  - E2c_161 (3 members, 161 cols)
  - E2c_161+ENetCox (4 members, 161 cols)
Compares against E2c_repro_115, E2c_161+ENetCox, and frozen baseline
(experiments/baseline/oof_rank_ensemble.npy) with paired SE, wins/50, and
patient-level bootstrap 95% CI (2000 resamples, seed 42).
Also logs full ElasticNetCox diagnostics across all 50 folds (115 and 161 cols).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.load import load_train, load_all_longitudinal, ID_COL, TARGET_TIME, TARGET_EVENT
from src.features.baseline import build_features, usable_columns, feature_groups
from src.features.phase2 import build_all_phase2_families
from src.evaluation.harness import _split_trial_like, _stress_exclude_cols
from src.models.cox_ridge import CoxRidge, _prep_fit, _prep_apply
from src.models.xgb_cox import XGBCox
from src.models.martingale import ETMart
from src.models.ensemble import rank01


def fast_c(y_true: np.ndarray, y_score: np.ndarray, event: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score) & np.isfinite(event)
    if mask.sum() < 2:
        return float("nan")
    return float(concordance_index(y_true[mask], -y_score[mask], event[mask]))


def tie_fraction(arr: np.ndarray) -> float:
    """Fraction of elements sharing a rounded value with at least one other element."""
    vals = np.asarray(arr, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) <= 1:
        return 0.0
    _, counts = np.unique(np.round(vals, 12), return_counts=True)
    return float(np.sum(counts[counts > 1]) / len(vals))


def get_clinical_cols(F: pd.DataFrame) -> list[str]:
    keep = usable_columns(F)
    G = feature_groups(keep)
    core = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    return [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]


def load_frozen_splits(F_index: pd.Index) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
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


def make_stress_views(X: pd.DataFrame, jitter: float = 0.05, shift: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame]:
    perturb_cols = _stress_exclude_cols(X)
    X_jit = X.copy()
    rng = np.random.default_rng(0)
    if perturb_cols:
        X_jit[perturb_cols] = X_jit[perturb_cols] * (1.0 + jitter * rng.standard_normal(X_jit[perturb_cols].shape))
    X_sh = X.copy()
    if perturb_cols:
        X_sh[perturb_cols] = X_sh[perturb_cols] + shift
    return X_jit, X_sh


def fit_enet_with_diagnostics(
    label: str,
    X: pd.DataFrame,
    X_jit: pd.DataFrame,
    X_sh: pd.DataFrame,
    y: np.ndarray,
    event: np.ndarray,
    splits: list[tuple[int, int, np.ndarray, np.ndarray]],
    penalizer: float = 0.2,
    l1_ratio: float = 0.5,
) -> tuple[dict, dict]:
    t0 = time.time()
    n = len(X)
    oof = np.full((n, 10), np.nan)
    oof_jit = np.full((n, 10), np.nan)
    oof_sh = np.full((n, 10), np.nan)
    fold_c = np.full(50, np.nan)
    stress_c = np.full(50, np.nan)
    shift_c = np.full(50, np.nan)

    converged = 0
    fell_back = 0
    nonzero_counts = []
    ties_clean, ties_jit, ties_sh = [], [], []

    for idx, (rep, fold, tr, te) in enumerate(splits):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        Xte_j, Xte_s = X_jit.iloc[te], X_sh.iloc[te]
        st = _prep_fit(Xtr)
        Ztr = _prep_apply(st, Xtr)
        sd = Ztr.std(axis=0)
        keep_idx = np.where(sd > 1e-8)[0]
        Ztr_k = Ztr[:, keep_idx]
        cols_k = [f"f{i}" for i in range(Ztr_k.shape[1])]
        df = pd.DataFrame(Ztr_k, columns=cols_k)
        df["T"] = y[tr]
        df["E"] = event[tr]
        try:
            cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
            cph.fit(df, duration_col="T", event_col="E", show_progress=False)
            converged += 1
            coefs = cph.params_.to_numpy(dtype=float)
            nonzero_counts.append(int(np.sum(np.abs(coefs) > 1e-4)))
            p = cph.predict_log_partial_hazard(pd.DataFrame(_prep_apply(st, Xte)[:, keep_idx], columns=cols_k)).to_numpy(dtype=float).ravel()
            pj = cph.predict_log_partial_hazard(pd.DataFrame(_prep_apply(st, Xte_j)[:, keep_idx], columns=cols_k)).to_numpy(dtype=float).ravel()
            ps = cph.predict_log_partial_hazard(pd.DataFrame(_prep_apply(st, Xte_s)[:, keep_idx], columns=cols_k)).to_numpy(dtype=float).ravel()
        except Exception:
            fell_back += 1
            fb = CoxRidge(l2=max(penalizer, 0.5)).fit(Xtr, y[tr], event[tr])
            nonzero_counts.append(int(np.sum(np.abs(fb.beta) > 1e-4)))
            p = fb.predict(Xte)
            pj = fb.predict(Xte_j)
            ps = fb.predict(Xte_s)

        oof[te, rep] = p
        oof_jit[te, rep] = pj
        oof_sh[te, rep] = ps
        fold_c[idx] = fast_c(y[te], p, event[te])
        stress_c[idx] = fast_c(y[te], pj, event[te])
        shift_c[idx] = fast_c(y[te], ps, event[te])
        ties_clean.append(tie_fraction(p))
        ties_jit.append(tie_fraction(pj))
        ties_sh.append(tie_fraction(ps))

    dt = time.time() - t0
    diag = {
        "label": label,
        "n_cols": int(X.shape[1]),
        "converged_folds": converged,
        "fallback_folds": fell_back,
        "fold_c_mean": round(float(np.nanmean(fold_c)), 5),
        "fold_c_sd": round(float(np.nanstd(fold_c, ddof=1)), 5),
        "fold_c_min": round(float(np.nanmin(fold_c)), 5),
        "fold_c_max": round(float(np.nanmax(fold_c)), 5),
        "folds_below_0.5": int(np.sum(fold_c < 0.5)),
        "nonzero_mean": round(float(np.mean(nonzero_counts)), 2),
        "nonzero_min": int(np.min(nonzero_counts)),
        "nonzero_max": int(np.max(nonzero_counts)),
        "tie_frac_clean_mean": round(float(np.mean(ties_clean)), 5),
        "tie_frac_stress_mean": round(float(np.mean(ties_jit)), 5),
        "tie_frac_shift_mean": round(float(np.mean(ties_sh)), 5),
        "runtime_50f_s": round(dt, 2),
        "est_1fit_s": round(dt / 50.0, 2),
    }
    res = {
        "oof": oof, "oof_jit": oof_jit, "oof_sh": oof_sh,
        "fold_c": fold_c, "stress_c": stress_c, "shift_c": shift_c,
        "runtime_50f_s": round(dt, 2),
    }
    return res, diag


def fit_base_3(X, X_jit, X_sh, y, event, splits) -> dict:
    names = ["CoxRidge_0.05", "XGBCox", "ETMart"]
    facs = [lambda: CoxRidge(l2=0.05), lambda: XGBCox(), lambda: ETMart()]
    out = {}
    for nm, fac in zip(names, facs):
        t0 = time.time()
        n = len(X)
        oof = np.full((n, 10), np.nan)
        oof_j = np.full((n, 10), np.nan)
        oof_s = np.full((n, 10), np.nan)
        for rep, fold, tr, te in splits:
            m = fac().fit(X.iloc[tr], y[tr], event[tr])
            oof[te, rep] = m.predict(X.iloc[te])
            oof_j[te, rep] = m.predict(X_jit.iloc[te])
            oof_s[te, rep] = m.predict(X_sh.iloc[te])
        out[nm] = {"oof": oof, "oof_jit": oof_j, "oof_sh": oof_s, "runtime_50f_s": round(time.time() - t0, 2)}
    return out


def blend_members(member_list: list[dict], y, event, trial_mask, splits) -> dict:
    n = len(y)
    oof = np.full((n, 10), np.nan)
    oof_j = np.full((n, 10), np.nan)
    oof_s = np.full((n, 10), np.nan)
    fc = np.full(50, np.nan)
    tc = np.full(50, np.nan)
    sc = np.full(50, np.nan)
    shc = np.full(50, np.nan)
    for idx, (rep, fold, tr, te) in enumerate(splits):
        p = np.mean([rank01(m["oof"][te, rep]) for m in member_list], axis=0)
        pj = np.mean([rank01(m["oof_jit"][te, rep]) for m in member_list], axis=0)
        ps = np.mean([rank01(m["oof_sh"][te, rep]) for m in member_list], axis=0)
        oof[te, rep] = p
        oof_j[te, rep] = pj
        oof_s[te, rep] = ps
        fc[idx] = fast_c(y[te], p, event[te])
        sc[idx] = fast_c(y[te], pj, event[te])
        shc[idx] = fast_c(y[te], ps, event[te])
        tm = trial_mask[te]
        if tm.sum() >= 5 and event[te][tm].sum() >= 1:
            tc[idx] = fast_c(y[te][tm], p[tm], event[te][tm])
    return {
        "oof": oof, "fold_c": fc, "trial_fold_c": tc, "stress_c": sc, "shift_c": shc,
        "mean_fold_c": float(np.nanmean(fc)),
        "mean_trial_fold_c": float(np.nanmean(tc)),
        "mean_stress_c": float(np.nanmean(sc)),
        "mean_shift_c": float(np.nanmean(shc)),
        "runtime_50f_s": round(sum(m["runtime_50f_s"] for m in member_list), 2),
    }


def patient_boot_ci(oof_a: np.ndarray, oof_ref: np.ndarray, y: np.ndarray, event: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y)
    pa = np.nanmean(oof_a, axis=1)
    pr = np.nanmean(oof_ref, axis=1)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ii = rng.integers(0, n, size=n)
        deltas[b] = fast_c(y[ii], pa[ii], event[ii]) - fast_c(y[ii], pr[ii], event[ii])
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def pair_cmp(cand: dict, ref: dict, y: np.ndarray, event: np.ndarray, ref_name: str) -> dict:
    d = cand["fold_c"] - ref["fold_c"]
    lo, hi = patient_boot_ci(cand["oof"], ref["oof"], y, event)
    return {
        "vs": ref_name,
        "fold_mean_delta": round(float(np.nanmean(d)), 5),
        "paired_se": round(float(np.nanstd(d, ddof=1) / np.sqrt(np.sum(np.isfinite(d)))), 5),
        "wins": int(np.sum(d > 0)),
        "boot_ci_95": [round(lo, 5), round(hi, 5)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
    }


def main():
    train = load_train()
    tabs = load_all_longitudinal("train")
    F_base = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F_base.index).values.astype(float)
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F_base.index).values.astype(float)
    trial_mask = _split_trial_like(F_base)
    clin_cols = get_clinical_cols(F_base)
    splits = load_frozen_splits(F_base.index)

    # Frozen baseline OOF on exact frozen folds (unified fold-mean C)
    base_oof = np.load(ROOT / "experiments" / "baseline" / "oof_rank_ensemble.npy")
    base_fc = np.array([fast_c(y[te], base_oof[te, rep], event[te]) for rep, _, _, te in splits])
    base_tc = np.array([
        fast_c(y[te][trial_mask[te]], base_oof[te, rep][trial_mask[te]], event[te][trial_mask[te]])
        for rep, _, _, te in splits
    ])
    frozen_base = {
        "oof": base_oof,
        "fold_c": base_fc,
        "mean_fold_c": float(np.nanmean(base_fc)),
        "mean_trial_fold_c": float(np.nanmean(base_tc)),
    }
    print(f"Frozen Baseline (348 usable cols): fold_mean_C={frozen_base['mean_fold_c']:.4f}, trial_fold_mean_C={frozen_base['mean_trial_fold_c']:.4f}")

    # 115-col set
    X115 = F_base[clin_cols]
    X115_j, X115_s = make_stress_views(X115)
    print("\nFitting 115-col members + ENetCox diagnostics...")
    m115 = fit_base_3(X115, X115_j, X115_s, y, event, splits)
    enet115, diag115 = fit_enet_with_diagnostics("ENetCox_115", X115, X115_j, X115_s, y, event, splits)
    print("ENetCox_115 diag:", json.dumps(diag115))

    # 161-col set
    fams = build_all_phase2_families(train, tabs, F_base)
    all_p2 = pd.concat([df.reindex(F_base.index) for df in fams.values()], axis=1)
    p2_cols = [c for c in usable_columns(all_p2) if c not in clin_cols]
    X161 = pd.concat([F_base[clin_cols], all_p2[p2_cols]], axis=1)
    X161_j, X161_s = make_stress_views(X161)
    print("\nFitting 161-col members + ENetCox diagnostics...")
    m161 = fit_base_3(X161, X161_j, X161_s, y, event, splits)
    enet161, diag161 = fit_enet_with_diagnostics("ENetCox_161", X161, X161_j, X161_s, y, event, splits)
    print("ENetCox_161 diag:", json.dumps(diag161))

    # Ensembles (ALL using unified fold-mean C!)
    e2c_115 = blend_members([m115["CoxRidge_0.05"], m115["XGBCox"], m115["ETMart"]], y, event, trial_mask, splits)
    e2c_115_enet = blend_members([m115["CoxRidge_0.05"], m115["XGBCox"], m115["ETMart"], enet115], y, event, trial_mask, splits)
    e2c_161 = blend_members([m161["CoxRidge_0.05"], m161["XGBCox"], m161["ETMart"]], y, event, trial_mask, splits)
    e2c_161_enet = blend_members([m161["CoxRidge_0.05"], m161["XGBCox"], m161["ETMart"], enet161], y, event, trial_mask, splits)

    print("\n=== UNIFIED FOLD-MEAN REGISTRY C SUMMARY ===")
    for nm, obj in [
        ("E2c_repro_115 (3)", e2c_115),
        ("E2c_115+ENetCox (4)", e2c_115_enet),
        ("E2c_161 (3)", e2c_161),
        ("E2c_161+ENetCox (4)", e2c_161_enet),
    ]:
        print(
            f"  {nm:22s}: fold_mean_C={obj['mean_fold_c']:.4f} "
            f"trial_fold_mean_C={obj['mean_trial_fold_c']:.4f} "
            f"stress_C={obj['mean_stress_c']:.4f} shift_C={obj['mean_shift_c']:.4f} "
            f"50f={obj['runtime_50f_s']}s"
        )

    print("\n=== PAIRED COMPARISONS (FOLD-MEAN DELTA, PAIRED SE, WINS/50, PATIENT BOOTSTRAP 95% CI) ===")
    cmps = [
        ("E2c_115+ENetCox", e2c_115_enet, e2c_115, "E2c_repro_115"),
        ("E2c_115+ENetCox", e2c_115_enet, e2c_161_enet, "E2c_161+ENetCox"),
        ("E2c_115+ENetCox", e2c_115_enet, frozen_base, "Frozen_Baseline"),
        ("E2c_161+ENetCox", e2c_161_enet, e2c_115, "E2c_repro_115"),
        ("E2c_161+ENetCox", e2c_161_enet, e2c_161, "E2c_161"),
        ("E2c_161+ENetCox", e2c_161_enet, frozen_base, "Frozen_Baseline"),
    ]
    cmp_out = []
    for cname, cobj, robj, rname in cmps:
        r = pair_cmp(cobj, robj, y, event, rname)
        r["cand"] = cname
        cmp_out.append(r)
        print(
            f"  {cname:16s} vs {rname:16s}: "
            f"d={r['fold_mean_delta']:+.4f} ± {r['paired_se']:.4f} "
            f"({r['wins']}/50) CI={r['boot_ci_95']} excl0={r['ci_excludes_zero']}"
        )

    out = {
        "metric": "mean_fold_c (50 frozen folds from experiments/baseline/folds.parquet)",
        "frozen_baseline": {
            "mean_fold_c": round(frozen_base["mean_fold_c"], 5),
            "mean_trial_fold_c": round(frozen_base["mean_trial_fold_c"], 5),
        },
        "models": {
            nm: {
                "mean_fold_c": round(obj["mean_fold_c"], 5),
                "mean_trial_fold_c": round(obj["mean_trial_fold_c"], 5),
                "mean_stress_c": round(obj["mean_stress_c"], 5),
                "mean_shift_c": round(obj["mean_shift_c"], 5),
                "runtime_50f_s": obj["runtime_50f_s"],
            }
            for nm, obj in [
                ("E2c_repro_115", e2c_115),
                ("E2c_115+ENetCox", e2c_115_enet),
                ("E2c_161", e2c_161),
                ("E2c_161+ENetCox", e2c_161_enet),
            ]
        },
        "comparisons": cmp_out,
        "enet_diagnostics": {"115": diag115, "161": diag161},
        "p2_cols": p2_cols,
    }
    out_path = ROOT / "experiments" / "enet_diagnostics_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
