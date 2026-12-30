"""Verify fast c_index matches original c_index on random resamples."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from src.evaluation.harness import c_index
from src.evaluation.experiments import _load_data

X, y, event = _load_data()
baseline_oof = np.load("experiments/baseline/oof_rank_ensemble.npy")
e2c_oof = np.load("experiments/e2c/oof_rank_ensemble.npy")

n = len(y)
n_repeats = baseline_oof.shape[1]
rng = np.random.default_rng(42)


def precompute_matrices(y_arr, event_arr, pred_arr):
    y_lt = y_arr[:, None] < y_arr[None, :]
    y_gt = y_arr[:, None] > y_arr[None, :]
    e1 = event_arr == 1
    usable = (y_lt & e1[:, None]) | (y_gt & e1[None, :])
    pred_gt = pred_arr[:, None] > pred_arr[None, :]
    pred_lt = pred_arr[:, None] < pred_arr[None, :]
    pred_eq = pred_arr[:, None] == pred_arr[None, :]
    cond1 = y_lt & e1[:, None] & pred_gt
    cond2 = y_gt & e1[None, :] & pred_lt
    cond_tie = usable & pred_eq
    conc = np.where(cond1 | cond2, 1.0, np.where(cond_tie, 0.5, 0.0))
    conc = np.where(usable, conc, 0.0)
    return usable, conc


def c_index_fast(count, usable_mats, conc_mats):
    outer = np.outer(count, count)
    c_values = []
    for r in range(len(usable_mats)):
        total = np.sum(usable_mats[r] * outer) / 2.0
        concordant_sum = np.sum(conc_mats[r] * outer) / 2.0
        c_values.append(concordant_sum / total if total > 0 else float("nan"))
    return c_values


# Precompute for repeat 0
bu, bc = precompute_matrices(y, event, baseline_oof[:, 0])
eu, ec = precompute_matrices(y, event, e2c_oof[:, 0])

max_diff = 0.0
for t in range(10):
    idx = rng.integers(0, n, size=n)
    count = np.bincount(idx, minlength=n)
    fast_b = c_index_fast(count, [bu], [bc])[0]
    fast_e = c_index_fast(count, [eu], [ec])[0]
    y_rep = y[idx]
    e_rep = event[idx]
    slow_b = c_index(y_rep, baseline_oof[idx, 0], e_rep)
    slow_e = c_index(y_rep, e2c_oof[idx, 0], e_rep)
    diff_b = abs(fast_b - slow_b)
    diff_e = abs(fast_e - slow_e)
    max_diff = max(max_diff, diff_b, diff_e)
    print(f"Resample {t}: fast_b={fast_b:.6f} slow_b={slow_b:.6f} diff={diff_b:.2e} | fast_e={fast_e:.6f} slow_e={slow_e:.6f} diff={diff_e:.2e}")

print(f"\nMax absolute difference: {max_diff:.2e}")
print("VERIFICATION PASSED" if max_diff < 1e-10 else "VERIFICATION FAILED")
