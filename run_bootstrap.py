"""Run full 2000-resample patient-level bootstrap for E2c deltas."""
import warnings
warnings.filterwarnings("ignore")
import sys
import numpy as np
import pandas as pd
from src.evaluation.harness import c_index, _split_trial_like
from src.evaluation.experiments import _load_data

# Load data
X, y, event = _load_data()
tl_mask = _split_trial_like(X)
n_tl = int(tl_mask.sum())
print(f"Complete-record subset: {n_tl} patients out of {len(y)}", flush=True)

# Load OOF files
baseline_oof = np.load("experiments/baseline/oof_rank_ensemble.npy")
e2c_oof = np.load("experiments/e2c/oof_rank_ensemble.npy")
print(f"Loaded OOF: baseline {baseline_oof.shape}, e2c {e2c_oof.shape}", flush=True)

# Patient-level bootstrap on pooled OOF
rng = np.random.default_rng(42)
n = len(y)
n_repeats = baseline_oof.shape[1]

# Registry delta (all patients)
print("Starting registry delta bootstrap (2000 resamples)...", flush=True)
deltas_registry = []
for b in range(2000):
    idx = rng.integers(0, n, size=n)
    y_rep = y[idx]
    e_rep = event[idx]
    b_cs = []
    e_cs = []
    for r in range(n_repeats):
        b_pred = baseline_oof[idx, r]
        e_pred = e2c_oof[idx, r]
        b_cs.append(c_index(y_rep, b_pred, e_rep))
        e_cs.append(c_index(y_rep, e_pred, e_rep))
    b_c = float(np.nanmean(b_cs))
    e_c = float(np.nanmean(e_cs))
    deltas_registry.append(e_c - b_c)
    if (b + 1) % 200 == 0:
        print(f"  Registry bootstrap {b+1}/2000", flush=True)

lo_r = float(np.quantile(deltas_registry, 0.025))
hi_r = float(np.quantile(deltas_registry, 0.975))
print(f"E2c registry_delta bootstrap 95% CI (patient-level, n={n}): [{lo_r:+.6f}, {hi_r:+.6f}]", flush=True)

# Trial-like delta (subset)
print(f"Starting trial_like delta bootstrap (2000 resamples, n={n_tl} subset)...", flush=True)
sub_idx = np.where(tl_mask)[0]
n_sub = len(sub_idx)
baseline_oof_sub = baseline_oof[sub_idx]
e2c_oof_sub = e2c_oof[sub_idx]
y_sub = y[sub_idx]
event_sub = event[sub_idx]

deltas_tl = []
for b in range(2000):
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
    deltas_tl.append(e_c - b_c)
    if (b + 1) % 200 == 0:
        print(f"  Trial-like bootstrap {b+1}/2000", flush=True)

lo_tl = float(np.quantile(deltas_tl, 0.025))
hi_tl = float(np.quantile(deltas_tl, 0.975))
print(f"E2c trial_like_delta bootstrap 95% CI (patient-level, n={n_tl}): [{lo_tl:+.6f}, {hi_tl:+.6f}]", flush=True)

print("Bootstrap complete.", flush=True)
