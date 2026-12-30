"""Run Phase 2 (feature work) and Phase 3 (model diversity) experiments.

Evaluates every experiment on the exact same 10x5-fold CV splits used by
Phase 0/1 (RepeatedKFold n_splits=5, n_repeats=10, random_state=42),
reporting paired fold deltas against BOTH the frozen baseline ensemble
(registry_c=0.6314) and the Phase 1 E2c clinical-only candidate (0.6344).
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
from sklearn.model_selection import RepeatedKFold

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.load import load_train, load_all_longitudinal, ID_COL, TARGET_TIME, TARGET_EVENT
from src.features.baseline import build_features, usable_columns, feature_groups
from src.features.phase2 import build_all_phase2_families, clinical_risk_score_v2
from src.evaluation.harness import _split_trial_like
from src.models.cox_ridge import CoxRidge
from src.models.xgb_cox import XGBCox
from src.models.martingale import ETMart
from src.models.ensemble import RankEnsemble, rank01
from src.models.phase3 import (
    LGBMMart,
    RidgeMart,
    PseudoObsRidge,
    ElasticNetCox,
    FastStabilityCox,
)


def fast_c(y_true: np.ndarray, y_score: np.ndarray, event: np.ndarray) -> float:
    """Harrell's C-index via lifelines (higher score = higher risk)."""
    mask = np.isfinite(y_true) & np.isfinite(y_score) & np.isfinite(event)
    if mask.sum() < 2:
        return float("nan")
    # lifelines expects predicted *survival time* (higher = longer), so negate risk
    return float(concordance_index(y_true[mask], -y_score[mask], event[mask]))


def get_clinical_cols(F: pd.DataFrame) -> list[str]:
    keep = usable_columns(F)
    G = feature_groups(keep)
    core = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    return [c for c in core if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]


def eval_model_cv(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    event: np.ndarray,
    trial_mask: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    model_factory,
    extra_risk: np.ndarray | None = None,
    extra_weight: float = 0.0,
) -> dict:
    """Run paired 10x5-fold CV and return per-fold scores + OOF array."""
    t0 = time.time()
    n_repeats = 10
    n_folds = 5
    fold_c = np.full(len(splits), np.nan)
    trial_c = np.full(len(splits), np.nan)
    oof = np.full((len(X), n_repeats), np.nan)

    for idx, (tr, te) in enumerate(splits):
        rep = idx // n_folds
        m = model_factory()
        m.fit(X.iloc[tr], y[tr], event[tr])
        pred = np.asarray(m.predict(X.iloc[te]), dtype=float)
        if extra_risk is not None and extra_weight > 0.0:
            pred = (1.0 - extra_weight) * rank01(pred) + extra_weight * rank01(extra_risk[te])
        oof[te, rep] = pred
        fold_c[idx] = fast_c(y[te], pred, event[te])
        te_trial = trial_mask[te]
        if te_trial.sum() >= 5 and event[te][te_trial].sum() >= 1:
            trial_c[idx] = fast_c(y[te][te_trial], pred[te_trial], event[te][te_trial])

    dt = time.time() - t0
    pooled_reg = np.mean([fast_c(y, oof[:, r], event) for r in range(n_repeats)])
    pooled_trial = np.mean([fast_c(y[trial_mask], oof[trial_mask, r], event[trial_mask]) for r in range(n_repeats)])
    return {
        "name": name,
        "fold_c": fold_c,
        "trial_c": trial_c,
        "oof": oof,
        "mean_fold_c": float(np.nanmean(fold_c)),
        "mean_trial_fold_c": float(np.nanmean(trial_c)),
        "pooled_registry_c": float(pooled_reg),
        "pooled_trial_c": float(pooled_trial),
        "n_cols": int(X.shape[1]),
        "runtime_sec": round(dt, 2),
    }


def summarize_vs_ref(res: dict, ref: dict, label: str) -> dict:
    d = res["fold_c"] - ref["fold_c"]
    dt = res["trial_c"] - ref["trial_c"]
    return {
        f"delta_vs_{label}": float(np.nanmean(d)),
        f"se_vs_{label}": float(np.nanstd(d, ddof=1) / np.sqrt(np.sum(np.isfinite(d)))),
        f"wins_vs_{label}": int(np.sum(d > 0)),
        f"n_pairs_{label}": int(np.sum(np.isfinite(d))),
        f"trial_delta_vs_{label}": float(np.nanmean(dt)),
        f"pooled_delta_vs_{label}": float(res["pooled_registry_c"] - ref["pooled_registry_c"]),
    }


def main():
    print("Loading data and building baseline features...")
    train = load_train()
    tabs = load_all_longitudinal("train")
    F_base = build_features(train, tabs)
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F_base.index).values.astype(float)
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F_base.index).values.astype(float)
    trial_mask = _split_trial_like(F_base)
    clin_cols = get_clinical_cols(F_base)

    print(f"Loaded n={len(F_base)}, events={int(event.sum())}, trial_like={int(trial_mask.sum())}")
    print(f"Baseline features: {F_base.shape[1]}, E2c clinical cols: {len(clin_cols)}")

    rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
    splits = list(rkf.split(F_base))

    # Build frozen baseline fold_c from Phase 0 store for reference
    base_scores = json.loads((ROOT / "experiments" / "baseline" / "ensemble_scores.json").read_text())
    base_fold_c = np.asarray(base_scores["fold_c"], dtype=float).ravel()
    base_ref = {
        "fold_c": base_fold_c,
        "trial_c": np.full(len(splits), base_scores["trial_like_c"]),
        "pooled_registry_c": base_scores["registry_c"],
    }

    e2c_factory = lambda: RankEnsemble([
        lambda: CoxRidge(l2=0.05),
        lambda: XGBCox(),
        lambda: ETMart(),
    ])

    print("\n=== Reference: E2c (Clinical-only RankEnsemble) ===")
    e2c_res = eval_model_cv("E2c_clinical_base", F_base[clin_cols], y, event, trial_mask, splits, e2c_factory)
    s_b = summarize_vs_ref(e2c_res, base_ref, "base")
    print(
        f"E2c: pooled_reg={e2c_res['pooled_registry_c']:.4f} "
        f"mean_fold={e2c_res['mean_fold_c']:.4f} "
        f"pooled_trial={e2c_res['pooled_trial_c']:.4f} "
        f"vs_base={s_b['delta_vs_base']:+.4f} ({s_b['wins_vs_base']}/50) "
        f"cols={e2c_res['n_cols']} time={e2c_res['runtime_sec']}s"
    )

    # ============================================================
    # PHASE 2: Literature-driven feature families (one at a time)
    # ============================================================
    print("\n=== PHASE 2: Feature Families (one at a time on top of E2c) ===")
    families = build_all_phase2_families(train, tabs, F_base)
    phase2_results = []
    kept_families = []

    # Check hand-made clinical risk score standalone signal
    risk_score = clinical_risk_score_v2(F_base).values
    risk_c = fast_c(y, risk_score, event)
    risk_trial_c = fast_c(y[trial_mask], risk_score[trial_mask], event[trial_mask])
    print(f"Standalone clinical_risk_score_v2: registry_C={risk_c:.4f}, trial_like_C={risk_trial_c:.4f}")

    for fam_name, fam_df in families.items():
        # Reindex to F_base and keep only usable columns
        fam_df = fam_df.reindex(F_base.index)
        usable_fam = [c for c in usable_columns(fam_df) if c not in clin_cols]
        if not usable_fam:
            print(f"  {fam_name}: no usable new columns, skipping")
            continue
        X_fam = pd.concat([F_base[clin_cols], fam_df[usable_fam]], axis=1)
        res = eval_model_cv(f"P2_{fam_name}", X_fam, y, event, trial_mask, splits, e2c_factory)
        s_e = summarize_vs_ref(res, e2c_res, "e2c")
        s_base = summarize_vs_ref(res, base_ref, "base")
        kept = (s_e["delta_vs_e2c"] > 0.0005 and s_e["wins_vs_e2c"] >= 26)
        if kept:
            kept_families.append((fam_name, usable_fam))
        rec = {
            "phase": "2",
            "name": res["name"],
            "n_new_cols": len(usable_fam),
            "n_cols": res["n_cols"],
            "pooled_registry_c": res["pooled_registry_c"],
            "pooled_trial_c": res["pooled_trial_c"],
            "mean_fold_c": res["mean_fold_c"],
            "runtime_sec": res["runtime_sec"],
            "kept_vs_e2c": kept,
            **s_e,
            **s_base,
        }
        phase2_results.append(rec)
        print(
            f"  {res['name']:20s} (+{len(usable_fam):2d} cols): "
            f"reg={res['pooled_registry_c']:.4f} trial={res['pooled_trial_c']:.4f} "
            f"d_e2c={s_e['delta_vs_e2c']:+.4f} ({s_e['wins_vs_e2c']}/50) "
            f"d_base={s_base['delta_vs_base']:+.4f} kept={kept} ({res['runtime_sec']}s)"
        )

    # Combined: all Phase 2 families together
    all_p2_df = pd.concat([df.reindex(F_base.index) for df in families.values()], axis=1)
    all_p2_usable = [c for c in usable_columns(all_p2_df) if c not in clin_cols]
    X_all_p2 = pd.concat([F_base[clin_cols], all_p2_df[all_p2_usable]], axis=1)
    res_all_p2 = eval_model_cv("P2_ALL_families", X_all_p2, y, event, trial_mask, splits, e2c_factory)
    s_e = summarize_vs_ref(res_all_p2, e2c_res, "e2c")
    s_base = summarize_vs_ref(res_all_p2, base_ref, "base")
    phase2_results.append({
        "phase": "2",
        "name": res_all_p2["name"],
        "n_new_cols": len(all_p2_usable),
        "n_cols": res_all_p2["n_cols"],
        "pooled_registry_c": res_all_p2["pooled_registry_c"],
        "pooled_trial_c": res_all_p2["pooled_trial_c"],
        "mean_fold_c": res_all_p2["mean_fold_c"],
        "runtime_sec": res_all_p2["runtime_sec"],
        **s_e,
        **s_base,
    })
    print(
        f"  {'P2_ALL_families':20s} (+{len(all_p2_usable):2d} cols): "
        f"reg={res_all_p2['pooled_registry_c']:.4f} trial={res_all_p2['pooled_trial_c']:.4f} "
        f"d_e2c={s_e['delta_vs_e2c']:+.4f} ({s_e['wins_vs_e2c']}/50) "
        f"d_base={s_base['delta_vs_base']:+.4f} ({res_all_p2['runtime_sec']}s)"
    )

    # E2c + 20% clinical_risk_score_v2 shrinkage prior
    res_prior = eval_model_cv(
        "P2_E2c_plus_20pct_risk_score",
        F_base[clin_cols],
        y,
        event,
        trial_mask,
        splits,
        e2c_factory,
        extra_risk=risk_score,
        extra_weight=0.20,
    )
    s_e = summarize_vs_ref(res_prior, e2c_res, "e2c")
    s_base = summarize_vs_ref(res_prior, base_ref, "base")
    phase2_results.append({
        "phase": "2",
        "name": res_prior["name"],
        "n_new_cols": 0,
        "n_cols": res_prior["n_cols"],
        "pooled_registry_c": res_prior["pooled_registry_c"],
        "pooled_trial_c": res_prior["pooled_trial_c"],
        "mean_fold_c": res_prior["mean_fold_c"],
        "runtime_sec": res_prior["runtime_sec"],
        **s_e,
        **s_base,
    })
    print(
        f"  {'P2_E2c+20%_risk':20s}: "
        f"reg={res_prior['pooled_registry_c']:.4f} trial={res_prior['pooled_trial_c']:.4f} "
        f"d_e2c={s_e['delta_vs_e2c']:+.4f} ({s_e['wins_vs_e2c']}/50) "
        f"d_base={s_base['delta_vs_base']:+.4f}"
    )

    # Choose feature matrix for Phase 3: E2c + kept families (if any improve E2c meaningfully)
    if kept_families:
        kept_cols = [c for _, cols in kept_families for c in cols]
        X_p3 = pd.concat([F_base[clin_cols], all_p2_df[kept_cols]], axis=1)
        p3_feat_label = f"E2c + {[n for n, _ in kept_families]} ({X_p3.shape[1]} cols)"
    else:
        X_p3 = F_base[clin_cols]
        p3_feat_label = f"E2c ({X_p3.shape[1]} cols)"

    # ============================================================
    # PHASE 3: Model Diversity
    # ============================================================
    print(f"\n=== PHASE 3: Model Diversity on {p3_feat_label} ===")
    model_specs = [
        ("P3_CoxRidge_l2_0.05", lambda: CoxRidge(l2=0.05)),
        ("P3_CoxRidge_l2_0.5", lambda: CoxRidge(l2=0.5)),
        ("P3_XGBCox", lambda: XGBCox()),
        ("P3_ETMart", lambda: ETMart()),
        ("P3_LGBMMart", lambda: LGBMMart()),
        ("P3_RidgeMart", lambda: RidgeMart(alpha=150.0)),
        ("P3_PseudoObsRidge", lambda: PseudoObsRidge(horizons=(180.0, 365.0, 540.0), alpha=200.0)),
        ("P3_ElasticNetCox", lambda: ElasticNetCox(penalizer=0.2, l1_ratio=0.5)),
        ("P3_StabilityCox", lambda: FastStabilityCox(penalizer=0.2, l1_ratio=0.8, n_subsamples=15, threshold=0.5)),
    ]

    p3_model_results = {}
    phase3_results = []
    for m_name, m_factory in model_specs:
        res = eval_model_cv(m_name, X_p3, y, event, trial_mask, splits, m_factory)
        p3_model_results[m_name] = res
        s_e = summarize_vs_ref(res, e2c_res, "e2c")
        s_base = summarize_vs_ref(res, base_ref, "base")
        rec = {
            "phase": "3",
            "name": m_name,
            "n_cols": res["n_cols"],
            "pooled_registry_c": res["pooled_registry_c"],
            "pooled_trial_c": res["pooled_trial_c"],
            "mean_fold_c": res["mean_fold_c"],
            "runtime_sec": res["runtime_sec"],
            **s_e,
            **s_base,
        }
        phase3_results.append(rec)
        print(
            f"  {m_name:22s}: reg={res['pooled_registry_c']:.4f} "
            f"trial={res['pooled_trial_c']:.4f} "
            f"d_e2c={s_e['delta_vs_e2c']:+.4f} ({s_e['wins_vs_e2c']}/50) "
            f"d_base={s_base['delta_vs_base']:+.4f} ({res['runtime_sec']}s)"
        )

    # Evaluate diverse Phase 3 rank ensembles built from stored OOF predictions (zero extra fitting cost!)
    def eval_oof_blend(blend_name: str, member_names: list[str], weights: list[float] | None = None) -> dict:
        w = np.ones(len(member_names)) if weights is None else np.asarray(weights, float)
        w = w / w.sum()
        fold_c = np.full(len(splits), np.nan)
        trial_c = np.full(len(splits), np.nan)
        oof = np.full((len(X_p3), 10), np.nan)
        for idx, (_, te) in enumerate(splits):
            rep = idx // 5
            preds = [rank01(p3_model_results[nm]["oof"][te, rep]) for nm in member_names]
            blend_pred = sum(wi * pi for wi, pi in zip(w, preds))
            oof[te, rep] = blend_pred
            fold_c[idx] = fast_c(y[te], blend_pred, event[te])
            te_trial = trial_mask[te]
            if te_trial.sum() >= 5 and event[te][te_trial].sum() >= 1:
                trial_c[idx] = fast_c(y[te][te_trial], blend_pred[te_trial], event[te][te_trial])
        pooled_reg = float(np.mean([fast_c(y, oof[:, r], event) for r in range(10)]))
        pooled_trial = float(np.mean([fast_c(y[trial_mask], oof[trial_mask, r], event[trial_mask]) for r in range(10)]))
        res = {
            "name": blend_name,
            "fold_c": fold_c,
            "trial_c": trial_c,
            "oof": oof,
            "mean_fold_c": float(np.nanmean(fold_c)),
            "pooled_registry_c": pooled_reg,
            "pooled_trial_c": pooled_trial,
            "n_cols": X_p3.shape[1],
            "runtime_sec": 0.0,
        }
        s_e = summarize_vs_ref(res, e2c_res, "e2c")
        s_base = summarize_vs_ref(res, base_ref, "base")
        rec = {
            "phase": "3_blend",
            "name": blend_name,
            "members": member_names,
            "n_cols": res["n_cols"],
            "pooled_registry_c": pooled_reg,
            "pooled_trial_c": pooled_trial,
            "mean_fold_c": res["mean_fold_c"],
            **s_e,
            **s_base,
        }
        print(
            f"  {blend_name:28s}: reg={pooled_reg:.4f} trial={pooled_trial:.4f} "
            f"d_e2c={s_e['delta_vs_e2c']:+.4f} ({s_e['wins_vs_e2c']}/50) "
            f"d_base={s_base['delta_vs_base']:+.4f}"
        )
        return rec

    print("\n=== PHASE 3: Diverse Rank Ensembles ===")
    blend_results = [
        eval_oof_blend("P3B_E2c_repro", ["P3_CoxRidge_l2_0.05", "P3_XGBCox", "P3_ETMart"]),
        eval_oof_blend("P3B_E2c+LGBM", ["P3_CoxRidge_l2_0.05", "P3_XGBCox", "P3_ETMart", "P3_LGBMMart"]),
        eval_oof_blend("P3B_E2c+ENetCox", ["P3_CoxRidge_l2_0.05", "P3_XGBCox", "P3_ETMart", "P3_ElasticNetCox"]),
        eval_oof_blend("P3B_E2c+PseudoObs", ["P3_CoxRidge_l2_0.05", "P3_XGBCox", "P3_ETMart", "P3_PseudoObsRidge"]),
        eval_oof_blend("P3B_E2c+RidgeMart", ["P3_CoxRidge_l2_0.05", "P3_XGBCox", "P3_ETMart", "P3_RidgeMart"]),
        eval_oof_blend("P3B_E2c+StabilityCox", ["P3_CoxRidge_l2_0.05", "P3_XGBCox", "P3_ETMart", "P3_StabilityCox"]),
        eval_oof_blend(
            "P3B_Diverse_6",
            [
                "P3_CoxRidge_l2_0.5",
                "P3_ElasticNetCox",
                "P3_StabilityCox",
                "P3_XGBCox",
                "P3_LGBMMart",
                "P3_ETMart",
            ],
        ),
        eval_oof_blend(
            "P3B_Diverse_All8",
            [
                "P3_CoxRidge_l2_0.5",
                "P3_ElasticNetCox",
                "P3_StabilityCox",
                "P3_XGBCox",
                "P3_LGBMMart",
                "P3_ETMart",
                "P3_RidgeMart",
                "P3_PseudoObsRidge",
            ],
        ),
    ]

    # Save summary JSON
    out = {
        "baseline_ref": {
            "registry_c": base_scores["registry_c"],
            "trial_like_c": base_scores["trial_like_c"],
        },
        "e2c_ref": {
            "pooled_registry_c": e2c_res["pooled_registry_c"],
            "pooled_trial_c": e2c_res["pooled_trial_c"],
            "mean_fold_c": e2c_res["mean_fold_c"],
            "n_cols": e2c_res["n_cols"],
        },
        "clinical_risk_score_v2_standalone": {
            "registry_c": risk_c,
            "trial_like_c": risk_trial_c,
        },
        "phase2_kept_families": [n for n, _ in kept_families],
        "phase3_feature_set": p3_feat_label,
        "phase2_results": phase2_results,
        "phase3_results": phase3_results,
        "phase3_blends": blend_results,
    }
    out_path = ROOT / "experiments" / "phase2_phase3_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
