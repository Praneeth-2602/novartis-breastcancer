"""Generate frozen baseline store (D1).

Creates experiments/baseline/ with folds.parquet, oof_<model>.npy, and meta.json.
These files are read-only after creation and are used by all later experiments.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load
from src.data.load import TARGET_TIME, TARGET_EVENT, ID_COL
from src.features.baseline import build_features, usable_columns, feature_groups
from src.models.cox_ridge import CoxRidge
from src.models.xgb_cox import XGBCox
from src.models.martingale import ETMart
from src.models.ensemble import RankEnsemble
from src.evaluation.folds import make_folds

BASELINE_DIR = Path("experiments/baseline")

N_REPEATS = 10
N_FOLDS = 5
SEEDS = list(range(N_REPEATS))


def generate_baseline_store():
    """Generate all D1 baseline store files."""
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- load data and build features ----
    train = load.load_train()
    tabs = load.load_all_longitudinal("train")

    F_all = build_features(train, tabs)
    keep = usable_columns(F_all)
    G = feature_groups(keep)
    CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
    NOSCHED = [c for c in keep if c not in G["schedule"]]

    F = F_all[keep].reset_index(drop=True)
    T = train[TARGET_TIME].values.astype(float)
    E = train[TARGET_EVENT].values.astype(int)
    ids = train[ID_COL].values
    n_train = len(ids)

    # ---- generate folds: 10 repeats x 5 folds, seeds 0-9 ----
    all_fold_rows = []
    for repeat_idx, seed in enumerate(SEEDS):
        folds = make_folds(T, E, k=N_FOLDS, repeats=1, seed=seed)
        for fold_idx, (_, tr, va) in enumerate(folds):
            for i in va:
                all_fold_rows.append({
                    "USUBJID": ids[i],
                    "repeat": repeat_idx,
                    "fold": fold_idx,
                })
    folds_df = pd.DataFrame(all_fold_rows)
    folds_df.to_parquet(BASELINE_DIR / "folds.parquet", index=False)

    # ---- generate OOF predictions for single models ----
    model_col_map = {
        "cox_ridge": CORE,
        "xgb_cox": NOSCHED,
        "et_mart": CORE,
    }

    oof_all = {}
    for model_name, cols in model_col_map.items():
        oof = np.full((n_train, N_REPEATS), np.nan)
        for repeat_idx, seed in enumerate(SEEDS):
            folds = make_folds(T, E, k=N_FOLDS, repeats=1, seed=seed)
            for fold_idx, (_, tr, va) in enumerate(folds):
                if model_name == "cox_ridge":
                    model = CoxRidge(l2=1.0, cols=cols)
                elif model_name == "xgb_cox":
                    model = XGBCox(cols=cols)
                elif model_name == "et_mart":
                    model = ETMart(cols=cols)
                model.fit(F.iloc[tr], T[tr], E[tr])
                oof[va, repeat_idx] = model.predict(F.iloc[va])
        oof_all[model_name] = oof
        np.save(BASELINE_DIR / f"oof_{model_name}.npy", oof)

    # ---- rank ensemble OOF ----
    oof = np.full((n_train, N_REPEATS), np.nan)
    for repeat_idx, seed in enumerate(SEEDS):
        folds = make_folds(T, E, k=N_FOLDS, repeats=1, seed=seed)
        for fold_idx, (_, tr, va) in enumerate(folds):
            ensemble = RankEnsemble([
                lambda: CoxRidge(l2=1.0, cols=CORE),
                lambda: XGBCox(cols=NOSCHED),
                lambda: ETMart(cols=CORE),
            ])
            ensemble.fit(F.iloc[tr], T[tr], E[tr])
            oof[va, repeat_idx] = ensemble.predict(F.iloc[va])
    oof_all["rank_ensemble"] = oof
    np.save(BASELINE_DIR / "oof_rank_ensemble.npy", oof)

    # ---- meta.json ----
    git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    feature_hash = hashlib.sha256(
        ",".join(sorted(keep)).encode()
    ).hexdigest()[:16]

    import sklearn
    import xgboost
    import scipy

    library_versions = {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "scipy": scipy.__version__,
    }

    runtime_s = time.time() - t0
    meta = {
        "git_hash": git_hash,
        "feature_hash": feature_hash,
        "n_repeats": N_REPEATS,
        "n_folds": N_FOLDS,
        "seeds": SEEDS,
        "library_versions": library_versions,
        "runtime_s": runtime_s,
        "column_lists": {
            "cox_ridge": CORE,
            "xgb_cox": NOSCHED,
            "et_mart": CORE,
            "rank_ensemble": {
                "cox_ridge": CORE,
                "xgb_cox": NOSCHED,
                "et_mart": CORE,
            },
        },
        "n_train": n_train,
        "n_features": len(keep),
    }

    with (BASELINE_DIR / "meta.json").open("w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"Baseline store generated in {runtime_s:.1f}s")
    print(f"  folds.parquet: {len(folds_df)} rows")
    for model_name, oof in oof_all.items():
        print(f"  oof_{model_name}.npy: {oof.shape}")
    print(f"  meta.json: {len(keep)} features, git={git_hash[:8]}")


if __name__ == "__main__":
    generate_baseline_store()
