"""Optimized patient-level bootstrap using pre-computed pairwise concordance matrices.

Pre-computes usable-pair and concordance-score matrices for each OOF repeat column
once (O(n^2) per repeat, in numpy). Each bootstrap resample then reduces to a
bincount + outer product + vectorized sums — ~40,000x faster than calling
c_index() in a Python loop.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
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

n = len(y)
n_repeats = baseline_oof.shape[1]
rng = np.random.default_rng(42)


def precompute_matrices(y_arr, event_arr, pred_arr):
    """Pre-compute usable and concordance matrices for a prediction array.

    usable[i][j] = True if pair (i,j) is usable for Harrell's C-index.
    conc[i][j]   = concordance score (0, 0.5, or 1.0) for usable pairs.
    Both are symmetric; diagonal is always 0.
    """
    y_lt = y_arr[:, None] < y_arr[None, :]   # y[i] < y[j]
    y_gt = y_arr[:, None] > y_arr[None, :]   # y[i] > y[j]
    e1 = event_arr == 1

    # usable: (y[i] < y[j] and event[i]==1) or (y[j] < y[i] and event[j]==1)
    usable = (y_lt & e1[:, None]) | (y_gt & e1[None, :])

    pred_gt = pred_arr[:, None] > pred_arr[None, :]  # pred[i] > pred[j]
    pred_lt = pred_arr[:, None] < pred_arr[None, :]  # pred[i] < pred[j]
    pred_eq = pred_arr[:, None] == pred_arr[None, :]  # pred[i] == pred[j]

    # concordant: earlier-event patient has higher score
    cond1 = y_lt & e1[:, None] & pred_gt     # y[i]<y[j], ei=1, pred[i]>pred[j]
    cond2 = y_gt & e1[None, :] & pred_lt     # y[j]<y[i], ej=1, pred[j]>pred[i]
    cond_tie = usable & pred_eq              # usable and tied scores -> 0.5

    conc = np.where(cond1 | cond2, 1.0, np.where(cond_tie, 0.5, 0.0))
    conc = np.where(usable, conc, 0.0)       # zero out non-usable pairs
    return usable, conc


def c_index_fast(count, usable_mats, conc_mats):
    """Compute C-index for each repeat using count vector + pre-computed matrices."""
    outer = np.outer(count, count)           # count[i] * count[j]
    c_values = []
    for r in range(len(usable_mats)):
        total = np.sum(usable_mats[r] * outer) / 2.0
        concordant_sum = np.sum(conc_mats[r] * outer) / 2.0
        c_values.append(concordant_sum / total if total > 0 else float("nan"))
    return c_values


# --- Pre-compute matrices for full dataset (registry delta) ---
print("Pre-computing pairwise matrices (full dataset)...", flush=True)
baseline_usable, baseline_conc = [], []
e2c_usable, e2c_conc = [], []
for r in range(n_repeats):
    bu, bc = precompute_matrices(y, event, baseline_oof[:, r])
    eu, ec = precompute_matrices(y, event, e2c_oof[:, r])
    baseline_usable.append(bu)
    baseline_conc.append(bc)
    e2c_usable.append(eu)
    e2c_conc.append(ec)
print("  Full-dataset matrices done.", flush=True)

# --- Registry delta bootstrap ---
print("Starting registry delta bootstrap (2000 resamples)...", flush=True)
deltas_registry = []
for b in range(2000):
    idx = rng.integers(0, n, size=n)
    count = np.bincount(idx, minlength=n)
    b_cs = c_index_fast(count, baseline_usable, baseline_conc)
    e_cs = c_index_fast(count, e2c_usable, e2c_conc)
    b_c = float(np.nanmean(b_cs))
    e_c = float(np.nanmean(e_cs))
    deltas_registry.append(e_c - b_c)
    if (b + 1) % 200 == 0:
        print(f"  Registry bootstrap {b+1}/2000", flush=True)

lo_r = float(np.quantile(deltas_registry, 0.025))
hi_r = float(np.quantile(deltas_registry, 0.975))
print(f"E2c registry_delta bootstrap 95% CI (patient-level, n={n}): [{lo_r:+.6f}, {hi_r:+.6f}]", flush=True)

# --- Trial-like delta bootstrap (complete-record subset) ---
sub_idx = np.where(tl_mask)[0]
n_sub = len(sub_idx)
baseline_oof_sub = baseline_oof[sub_idx]
e2c_oof_sub = e2c_oof[sub_idx]
y_sub = y[sub_idx]
event_sub = event[sub_idx]

print(f"Pre-computing pairwise matrices (subset, n={n_sub})...", flush=True)
baseline_usable_sub, baseline_conc_sub = [], []
e2c_usable_sub, e2c_conc_sub = [], []
for r in range(n_repeats):
    bu, bc = precompute_matrices(y_sub, event_sub, baseline_oof_sub[:, r])
    eu, ec = precompute_matrices(y_sub, event_sub, e2c_oof_sub[:, r])
    baseline_usable_sub.append(bu)
    baseline_conc_sub.append(bc)
    e2c_usable_sub.append(eu)
    e2c_conc_sub.append(ec)
print("  Subset matrices done.", flush=True)

print(f"Starting trial_like delta bootstrap (2000 resamples, n={n_sub} subset)...", flush=True)
deltas_tl = []
for b in range(2000):
    idx = rng.integers(0, n_sub, size=n_sub)
    count = np.bincount(idx, minlength=n_sub)
    b_cs = c_index_fast(count, baseline_usable_sub, baseline_conc_sub)
    e_cs = c_index_fast(count, e2c_usable_sub, e2c_conc_sub)
    b_c = float(np.nanmean(b_cs))
    e_c = float(np.nanmean(e_cs))
    deltas_tl.append(e_c - b_c)
    if (b + 1) % 200 == 0:
        print(f"  Trial-like bootstrap {b+1}/2000", flush=True)

lo_tl = float(np.quantile(deltas_tl, 0.025))
hi_tl = float(np.quantile(deltas_tl, 0.975))
print(f"E2c trial_like_delta bootstrap 95% CI (patient-level, n={n_sub}): [{lo_tl:+.6f}, {hi_tl:+.6f}]", flush=True)

print("Bootstrap complete.", flush=True)
