"""Phase 0 baseline verification — ported from the 0.71 baseline notebook.

Loads data, builds features, runs repeated 5-fold CV with CoxRidge, XGBCox,
ETMart, and RankEnsemble. Target: registry C ≈ 0.625.
"""

import sys, time
sys.path.insert(0, "/Users/praneethpalugula/P-drive/Projects/ml/novartis-breastcancer")

from src.data import load
from src.features.baseline import build_features, usable_columns, feature_groups
from src.models.cox_ridge import CoxRidge
from src.models.xgb_cox import XGBCox
from src.models.martingale import ETMart
from src.models.ensemble import RankEnsemble
from src.evaluation.folds import make_folds, run_cv

N_REPEATS = 3
SEED = 2026

# ---- load data ----
train = load.load_train()
test = load.load_test()
tabs = load.load_all_longitudinal("train")
test_tabs = load.load_all_longitudinal("test")

# ---- build features ----
t0 = time.perf_counter()
F_all = build_features(train, tabs)
F_test = build_features(test, test_tabs).reindex(columns=F_all.columns)
keep = usable_columns(F_all)
G = feature_groups(keep)
print(f"built {F_all.shape[1]} columns in {time.perf_counter() - t0:.2f} s; "
      f"{len(keep)} usable; { {k: len(v) for k, v in G.items()} }")

T = train.PROGRESSDAY.values.astype(float)
E = train.PROGRESS.values.astype(int)
F = F_all[keep].reset_index(drop=True)
CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
NOSCHED = [c for c in keep if c not in G["schedule"]]
print(f"core set {len(CORE)} | core + sparse {len(NOSCHED)}")

# ---- folds ----
folds = make_folds(T, E, k=5, repeats=N_REPEATS, seed=SEED)

# ---- models ----
MODELS = {
    "cox ridge (core)": lambda: CoxRidge(l2=1.0, cols=CORE),
    "xgb cox (core + sparse)": lambda: XGBCox(cols=NOSCHED),
    "martingale extra trees (core)": lambda: ETMart(cols=CORE),
}
RES = {}
for name, mk in MODELS.items():
    t0 = time.perf_counter()
    RES[name] = run_cv(mk, F, T, E, folds)
    r = RES[name]
    print(f"{name:32s} C {r['c'][0]:.4f} +- {r['c'][1]:.4f} | "
          f"stress {r['stress'][0]:.4f} | {time.perf_counter() - t0:.0f} s")

# ---- ensemble ----
ENSEMBLE = lambda: RankEnsemble([
    lambda: CoxRidge(l2=1.0, cols=CORE),
    lambda: XGBCox(cols=NOSCHED),
    lambda: ETMart(cols=CORE),
])
t0 = time.perf_counter()
RES["rank ensemble (3 members)"] = r = run_cv(ENSEMBLE, F, T, E, folds)
print(f"rank ensemble (3 members) C {r['c'][0]:.4f} +- {r['c'][1]:.4f} | "
      f"stress {r['stress'][0]:.4f} | {time.perf_counter() - t0:.0f} s")

best_single = max((v["c"][0], k) for k, v in RES.items() if "ensemble" not in k)
print(f"\nBest single: {best_single[1]} C={best_single[0]:.4f}")
print(f"Ensemble: C={RES['rank ensemble (3 members)']['c'][0]:.4f}")

# --- verify gate ---
ensemble_c = RES["rank ensemble (3 members)"]["c"][0]
if not (0.619 <= ensemble_c <= 0.630):
    print(f"\nVERIFY FAILED: ensemble C={ensemble_c:.4f} outside [0.619, 0.630]")
    sys.exit(1)
print(f"\nVERIFY PASSED: ensemble C={ensemble_c:.4f} in [0.619, 0.630]")
