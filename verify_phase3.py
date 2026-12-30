"""Rigorous frozen-fold verification of Phase 2 & Phase 3.

Fixes BOTH bugs from run_phase2_phase3.py:
  1. Loads the EXACT frozen folds from experiments/baseline/folds.parquet
     (instead of RepeatedKFold(random_state=42), which mismatched all 50 folds).
  2. Compares E2c_repro (115 cols) directly against stored experiments/e2c/oof_rank_ensemble.npy,
     and compares Phase 3 ensembles against the matching 161-col E2c_161 reference
     (so Phase 2 feature gains and Phase 3 model diversity gains are cleanly separated).

Also computes:
  - paired fold delta, paired SE, wins/50
  - patient-level bootstrap 95% CI (2000 resamples, seed 42)
  - stress C (5% multiplicative Gaussian jitter) & stress-shift C (+0.1 shift)
  - drop-one ablations on Diverse_7 (all fast members; StabilityCox excluded due to 2.75h runtime)
  - per-member runtime (50 folds & estimated single Kaggle fit)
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

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.load import load_train, load_all_longitudinal, ID_COL, TARGET_TIME, TARGET_EVENT, STUDYTYPE_COL
from src.features.baseline import build_features, usable_columns, feature_groups
from src.features.phase2 import build_all_phase2_families, clinical_risk_score_v2
from src.evaluation.harness import _split_trial_like, _stress_exclude_cols
from src.models.cox_ridge import CoxRidge
from src.models.xgb_cox import XGBCox
from src.models.martingale import ETMart
from src.models.ensemble import RankEnsemble, rank01
from src.models.phase3 import LGBMMart, RidgeMart, PseudoObsRidge, ElasticNetCox


def fast_c(y_true: np.ndarray, y_score: np.ndarray, event: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score) & np.isfinite(event)
    if mask.sum() < 2:
        return float("nan")
    return float(concordance_index(y_true[mask], -y_score[mask], event[mask]))


def get_clinical_cols(F: pd.DataFrame) -> list[str]:
    keep = usable_columns(F)
    G = feature_groups(keep)
    core = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    return [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]


def load_frozen_splits(F_index: pd.Index) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    folds_df = pd.read_parquet(ROOT / "experiments" / "baseline" / "folds.parquet")
    usubj_to_row = {u: i for i, u in enumerate(F_index)}
    n = len(F_index)
    all_idx = np.arange(n)
    splits = []
    for rep in range(10):
        for fold in range(5):
            mask = (folds_df["repeat"] == rep) & (folds_df["fold"] == fold)
            te_u = folds_df.loc[mask, "USUBJID"].values
            te = np.array([usubj_to_row[u] for u in te_u], dtype=int)
            tr = np.setdiff1d(all_idx, te, assume_unique=True)
            splits.append((rep, fold, tr, te))
    return splits


def make_stress_views(X: pd.DataFrame, jitter: float = 0.05, shift: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create deterministic perturbed versions matching harness.py semantics."""
    perturb_cols = _stress_exclude_cols(X)
    X_jit = X.copy()
    rng = np.random.default_rng(0)
    if perturb_cols:
        X_jit[perturb_cols] = X_jit[perturb_cols] * (1.0 + jitter * rng.standard_normal(X_jit[perturb_cols].shape))
    X_sh = X.copy()
    if perturb_cols:
        X_sh[perturb_cols] = X_sh[perturb_cols] + shift
    return X_jit, X_sh


def fit_member_cv(
    name: str,
    X: pd.DataFrame,
    X_jit: pd.DataFrame,
    X_sh: pd.DataFrame,
    y: np.ndarray,
    event: np.ndarray,
    trial_mask: np.ndarray,
    splits: list[tuple[int, int, np.ndarray, np.ndarray]],
    factory,
) -> dict:
    t0 = time.time()
    n = len(X)
    oof = np.full((n, 10), np.nan)
    oof_jit = np.full((n, 10), np.nan)
    oof_sh = np.full((n, 10), np.nan)
    fold_c = np.full(50, np.nan)
    stress_c = np.full(50, np.nan)
    shift_c = np.full(50, np.nan)
    for idx, (rep, fold, tr, te) in enumerate(splits):
        m = factory()
        m.fit(X.iloc[tr], y[tr], event[tr])
        p = np.asarray(m.predict(X.iloc[te]), dtype=float)
        pj = np.asarray(m.predict(X_jit.iloc[te]), dtype=float)
        ps = np.asarray(m.predict(X_sh.iloc[te]), dtype=float)
        oof[te, rep] = p
        oof_jit[te, rep] = pj
        oof_sh[te, rep] = ps
        fold_c[idx] = fast_c(y[te], p, event[te])
        stress_c[idx] = fast_c(y[te], pj, event[te])
        shift_c[idx] = fast_c(y[te], ps, event[te])
    dt = time.time() - t0
    return {
        "name": name,
        "oof": oof,
        "oof_jit": oof_jit,
        "oof_sh": oof_sh,
        "fold_c": fold_c,
        "stress_c": stress_c,
        "shift_c": shift_c,
        "pooled_reg": float(np.mean([fast_c(y, oof[:, r], event) for r in range(10)])),
        "pooled_trial": float(np.mean([fast_c(y[trial_mask], oof[trial_mask, r], event[trial_mask]) for r in range(10)])),
        "mean_stress": float(np.nanmean(stress_c)),
        "mean_shift": float(np.nanmean(shift_c)),
        "runtime_50f_s": round(dt, 2),
        "est_1fit_s": round(dt / 50.0, 2),
    }


def blend_oofs(
    name: str,
    member_dicts: list[dict],
    y: np.ndarray,
    event: np.ndarray,
    trial_mask: np.ndarray,
    splits: list[tuple[int, int, np.ndarray, np.ndarray]],
    weights: list[float] | None = None,
) -> dict:
    w = np.ones(len(member_dicts)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    n = len(y)
    oof = np.full((n, 10), np.nan)
    oof_jit = np.full((n, 10), np.nan)
    oof_sh = np.full((n, 10), np.nan)
    fold_c = np.full(50, np.nan)
    stress_c = np.full(50, np.nan)
    shift_c = np.full(50, np.nan)
    for idx, (rep, fold, tr, te) in enumerate(splits):
        p = sum(wi * rank01(md["oof"][te, rep]) for wi, md in zip(w, member_dicts))
        pj = sum(wi * rank01(md["oof_jit"][te, rep]) for wi, md in zip(w, member_dicts))
        ps = sum(wi * rank01(md["oof_sh"][te, rep]) for wi, md in zip(w, member_dicts))
        oof[te, rep] = p
        oof_jit[te, rep] = pj
        oof_sh[te, rep] = ps
        fold_c[idx] = fast_c(y[te], p, event[te])
        stress_c[idx] = fast_c(y[te], pj, event[te])
        shift_c[idx] = fast_c(y[te], ps, event[te])
    return {
        "name": name,
        "oof": oof,
        "oof_jit": oof_jit,
        "oof_sh": oof_sh,
        "fold_c": fold_c,
        "stress_c": stress_c,
        "shift_c": shift_c,
        "pooled_reg": float(np.mean([fast_c(y, oof[:, r], event) for r in range(10)])),
        "pooled_trial": float(np.mean([fast_c(y[trial_mask], oof[trial_mask, r], event[trial_mask]) for r in range(10)])),
        "mean_stress": float(np.nanmean(stress_c)),
        "mean_shift": float(np.nanmean(shift_c)),
        "runtime_50f_s": round(sum(md["runtime_50f_s"] for md in member_dicts), 2),
        "est_1fit_s": round(sum(md["est_1fit_s"] for md in member_dicts), 2),
    }


def patient_bootstrap_ci(
    oof_a: np.ndarray,
    oof_ref: np.ndarray,
    y: np.ndarray,
    event: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    # Use mean across repeats for speed and exactness over 2000 patient resamples
    pa = np.nanmean(oof_a, axis=1)
    pr = np.nanmean(oof_ref, axis=1)
    # Note: also report point estimate from per-repeat pooled average
    est = float(np.mean([fast_c(y, oof_a[:, r], event) - fast_c(y, oof_ref[:, r], event) for r in range(oof_a.shape[1])]))
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ii = rng.integers(0, n, size=n)
        deltas[b] = fast_c(y[ii], pa[ii], event[ii]) - fast_c(y[ii], pr[ii], event[ii])
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
    return est, float(lo), float(hi)


def compare(cand: dict, ref: dict, y: np.ndarray, event: np.ndarray, label: str) -> dict:
    d = cand["fold_c"] - ref["fold_c"]
    mean_d = float(np.nanmean(d))
    se_d = float(np.nanstd(d, ddof=1) / np.sqrt(np.sum(np.isfinite(d))))
    wins = int(np.sum(d > 0))
    est, lo, hi = patient_bootstrap_ci(cand["oof"], ref["oof"], y, event, n_boot=2000, seed=42)
    return {
        "vs": label,
        "paired_delta": round(mean_d, 5),
        "paired_se": round(se_d, 5),
        "wins": wins,
        "pooled_delta": round(est, 5),
        "boot_ci_95": [round(lo, 5), round(hi, 5)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "stress_delta": round(cand["mean_stress"] - ref["mean_stress"], 5),
        "shift_delta": round(cand["mean_shift"] - ref["mean_shift"], 5),
    }


def main():
    print("Loading data & EXACT frozen folds from experiments/baseline/folds.parquet...")
    train = load_train()
    tabs = load_all_longitudinal("train")
    F_base = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F_base.index).values.astype(float)
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F_base.index).values.astype(float)
    trial_mask = _split_trial_like(F_base)
    clin_cols = get_clinical_cols(F_base)
    splits = load_frozen_splits(F_base.index)
    print(f"n={len(F_base)}, events={int(event.sum())}, trial_like={int(trial_mask.sum())}, clin_cols={len(clin_cols)}, splits={len(splits)}")

    # 1. Verify stored E2c OOF vs E2c_repro (115 cols, exact frozen folds)
    print("\n=== STEP 1: Verify E2c_repro (115 cols, exact frozen folds) vs stored E2c OOF ===")
    X115 = F_base[clin_cols]
    X115_jit, X115_sh = make_stress_views(X115)
    e2c_orig_oof = np.load(ROOT / "experiments" / "e2c" / "oof_rank_ensemble.npy")
    e2c_orig_fold_c = np.array([fast_c(y[te], e2c_orig_oof[te, rep], event[te]) for rep, _, _, te in splits])
    e2c_orig_reg = float(np.mean([fast_c(y, e2c_orig_oof[:, r], event) for r in range(10)]))
    e2c_orig_trial = float(np.mean([fast_c(y[trial_mask], e2c_orig_oof[trial_mask, r], event[trial_mask]) for r in range(10)]))
    print(f"Stored E2c OOF: pooled_reg={e2c_orig_reg:.4f}, mean_fold={e2c_orig_fold_c.mean():.4f}, pooled_trial={e2c_orig_trial:.4f}")

    e2c_115_factory = lambda: RankEnsemble([lambda: CoxRidge(l2=0.05), lambda: XGBCox(), lambda: ETMart()])
    e2c_repro_115 = fit_member_cv("E2c_repro_115", X115, X115_jit, X115_sh, y, event, trial_mask, splits, e2c_115_factory)
    max_abs_diff = float(np.nanmax(np.abs(e2c_repro_115["oof"] - e2c_orig_oof)))
    d_repro = e2c_repro_115["fold_c"] - e2c_orig_fold_c
    print(
        f"E2c_repro_115:  pooled_reg={e2c_repro_115['pooled_reg']:.4f}, "
        f"mean_fold={e2c_repro_115['fold_c'].mean():.4f}, "
        f"pooled_trial={e2c_repro_115['pooled_trial']:.4f}, "
        f"stress={e2c_repro_115['mean_stress']:.4f}, shift={e2c_repro_115['mean_shift']:.4f}"
    )
    print(f"Diff vs stored E2c OOF: max_abs_pred_diff={max_abs_diff:.6f}, mean_fold_delta={d_repro.mean():+.6f}, wins={int(np.sum(d_repro>0))}/50")

    # Also test Phase 2 A_prior_dur alone on 127 cols with exact frozen folds
    fams = build_all_phase2_families(train, tabs, F_base)
    fam_a = fams["A_prior_dur"].reindex(F_base.index)
    fam_a_cols = [c for c in usable_columns(fam_a) if c not in clin_cols]
    X127 = pd.concat([F_base[clin_cols], fam_a[fam_a_cols]], axis=1)
    X127_jit, X127_sh = make_stress_views(X127)
    e2c_127 = fit_member_cv("E2c_plus_A_127", X127, X127_jit, X127_sh, y, event, trial_mask, splits, e2c_115_factory)

    # 2. Build 161-col Phase 2 matrix & fit all fast Phase 3 members on exact frozen folds
    print("\n=== STEP 2: Fit Phase 3 members on 161-col Phase 2 set (exact frozen folds) ===")
    all_p2 = pd.concat([df.reindex(F_base.index) for df in fams.values()], axis=1)
    all_p2_cols = [c for c in usable_columns(all_p2) if c not in clin_cols]
    X161 = pd.concat([F_base[clin_cols], all_p2[all_p2_cols]], axis=1)
    X161_jit, X161_sh = make_stress_views(X161)
    print(f"X161 shape: {X161.shape}")

    member_specs = [
        ("CoxRidge_0.05", lambda: CoxRidge(l2=0.05)),
        ("CoxRidge_0.5", lambda: CoxRidge(l2=0.5)),
        ("XGBCox", lambda: XGBCox()),
        ("ETMart", lambda: ETMart()),
        ("LGBMMart", lambda: LGBMMart()),
        ("RidgeMart", lambda: RidgeMart(alpha=150.0)),
        ("PseudoObsRidge", lambda: PseudoObsRidge(horizons=(180.0, 365.0, 540.0), alpha=200.0)),
        ("ElasticNetCox", lambda: ElasticNetCox(penalizer=0.2, l1_ratio=0.5)),
    ]

    members = {}
    for nm, fac in member_specs:
        md = fit_member_cv(nm, X161, X161_jit, X161_sh, y, event, trial_mask, splits, fac)
        members[nm] = md
        print(
            f"  {nm:16s}: reg={md['pooled_reg']:.4f} trial={md['pooled_trial']:.4f} "
            f"stress={md['mean_stress']:.4f} shift={md['mean_shift']:.4f} "
            f"50f={md['runtime_50f_s']}s (~{md['est_1fit_s']}s/fit)"
        )

    # Matching 161-col E2c reference (exact same 3 members as E2c)
    e2c_161 = blend_oofs("E2c_161", [members["CoxRidge_0.05"], members["XGBCox"], members["ETMart"]], y, event, trial_mask, splits)
    risk_score = clinical_risk_score_v2(F_base).values
    risk_oof = np.tile(risk_score[:, None], (1, 10))
    risk_md = {
        "name": "risk_score_v2",
        "oof": risk_oof,
        "oof_jit": risk_oof,  # binary/simple clinical prior; compute note below
        "oof_sh": risk_oof,
        "runtime_50f_s": 0.0,
        "est_1fit_s": 0.0,
    }

    # Build ensembles
    ens_specs = [
        ("E2c_161", ["CoxRidge_0.05", "XGBCox", "ETMart"]),
        ("E2c_161+ENetCox", ["CoxRidge_0.05", "XGBCox", "ETMart", "ElasticNetCox"]),
        ("E2c_161+PseudoObs", ["CoxRidge_0.05", "XGBCox", "ETMart", "PseudoObsRidge"]),
        ("E2c_161+LGBM", ["CoxRidge_0.05", "XGBCox", "ETMart", "LGBMMart"]),
        ("Diverse_6", ["CoxRidge_0.5", "ElasticNetCox", "XGBCox", "LGBMMart", "ETMart", "PseudoObsRidge"]),
        ("Diverse_7_AllFast", ["CoxRidge_0.5", "ElasticNetCox", "XGBCox", "LGBMMart", "ETMart", "RidgeMart", "PseudoObsRidge"]),
    ]

    print("\n=== APPLES-TO-APPLES vs E2c_repro_115 (Phase 2+3 combined) & vs E2c_161 (Phase 3 only) ===")
    comparisons = []
    # Phase 2 clean comparisons vs E2c_repro_115
    for tag, obj in [("E2c_plus_A_127", e2c_127), ("E2c_161", e2c_161)]:
        c115 = compare(obj, e2c_repro_115, y, event, "E2c_repro_115")
        print(
            f"  [P2] {tag:18s} reg={obj['pooled_reg']:.4f} trial={obj['pooled_trial']:.4f} "
            f"stress={obj['mean_stress']:.4f} shift={obj['mean_shift']:.4f} | "
            f"vs 115: d={c115['paired_delta']:+.4f}±{c115['paired_se']:.4f} ({c115['wins']}/50) "
            f"CI={c115['boot_ci_95']} excl0={c115['ci_excludes_zero']}"
        )
        comparisons.append({"name": tag, "reg": obj["pooled_reg"], "trial": obj["pooled_trial"], "stress": obj["mean_stress"], "shift": obj["mean_shift"], "runtime_50f_s": obj["runtime_50f_s"], "est_1fit_s": obj["est_1fit_s"], "vs_115": c115})

    ens_objs = {}
    for en_name, m_names in ens_specs:
        obj = blend_oofs(en_name, [members[m] for m in m_names], y, event, trial_mask, splits)
        ens_objs[en_name] = obj
        c161 = compare(obj, e2c_161, y, event, "E2c_161")
        c115 = compare(obj, e2c_repro_115, y, event, "E2c_repro_115")
        print(
            f"  [P3] {en_name:18s} reg={obj['pooled_reg']:.4f} trial={obj['pooled_trial']:.4f} "
            f"stress={obj['mean_stress']:.4f} shift={obj['mean_shift']:.4f} | "
            f"vs 161: d={c161['paired_delta']:+.4f}±{c161['paired_se']:.4f} ({c161['wins']}/50) CI={c161['boot_ci_95']} | "
            f"vs 115: d={c115['paired_delta']:+.4f} ({c115['wins']}/50) CI={c115['boot_ci_95']}"
        )
        comparisons.append({"name": en_name, "members": m_names, "reg": obj["pooled_reg"], "trial": obj["pooled_trial"], "stress": obj["mean_stress"], "shift": obj["mean_shift"], "runtime_50f_s": obj["runtime_50f_s"], "est_1fit_s": obj["est_1fit_s"], "vs_161": c161, "vs_115": c115})

    # 3. Drop-one ablations on Diverse_7_AllFast
    print("\n=== STEP 3: Drop-one ablations on Diverse_7_AllFast ===")
    base_d7 = ens_objs["Diverse_7_AllFast"]
    d7_members = ["CoxRidge_0.5", "ElasticNetCox", "XGBCox", "LGBMMart", "ETMart", "RidgeMart", "PseudoObsRidge"]
    ablations = []
    for drop in d7_members:
        keep = [m for m in d7_members if m != drop]
        ab = blend_oofs(f"drop_{drop}", [members[m] for m in keep], y, event, trial_mask, splits)
        c_d7 = compare(ab, base_d7, y, event, "Diverse_7_AllFast")
        print(
            f"  drop {drop:15s}: reg={ab['pooled_reg']:.4f} trial={ab['pooled_trial']:.4f} "
            f"d_vs_D7={c_d7['paired_delta']:+.4f}±{c_d7['paired_se']:.4f} ({c_d7['wins']}/50) "
            f"CI={c_d7['boot_ci_95']} (neg = dropped member helped)"
        )
        ablations.append({"dropped": drop, "reg": ab["pooled_reg"], "trial": ab["pooled_trial"], "vs_D7": c_d7})

    out = {
        "repro_check": {
            "folds_source": "experiments/baseline/folds.parquet",
            "stored_e2c_pooled_reg": round(e2c_orig_reg, 6),
            "stored_e2c_mean_fold": round(float(e2c_orig_fold_c.mean()), 6),
            "repro_115_pooled_reg": round(e2c_repro_115["pooled_reg"], 6),
            "repro_115_mean_fold": round(float(e2c_repro_115["fold_c"].mean()), 6),
            "max_abs_pred_diff": max_abs_diff,
            "mean_fold_delta_vs_stored": round(float(d_repro.mean()), 6),
            "wins_vs_stored": int(np.sum(d_repro > 0)),
        },
        "members_161": {
            k: {key: v for key, v in val.items() if not isinstance(v, np.ndarray)}
            for k, val in members.items()
        },
        "comparisons": comparisons,
        "drop_one_ablations_D7": ablations,
    }
    out_path = ROOT / "experiments" / "verify_phase3_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved verified results to {out_path}")


if __name__ == "__main__":
    main()
