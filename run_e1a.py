import warnings
warnings.filterwarnings("ignore")

import signal

signal.alarm(1800)  # per-script timeout: 30 minutes

import pandas as pd

from src.evaluation.experiments import (
    compute_per_column_rank_change,
    get_restricted_rank_cols,
    run_e1a,
    _load_data,
)

result = run_e1a(path="experiments/results.csv")
print(f"E1a: registry_c={result.mean_registry_c:.4f}")
print(f"E1a: pooled_per_repeat_registry_c={result.pooled_per_repeat_registry_c:.4f}")
print(f"E1a: paired_delta={result.paired_delta_mean:+.4f}")
if result.paired_delta_se is not None:
    print(f"E1a: paired_delta_se={result.paired_delta_se:.4f}")
print(f"E1a: wins={result.wins_out_of_folds}")
print(f"E1a: kept={result.kept}")
print(f"E1a: trial_like_c={result.mean_trial_like_c}")
print(f"E1a: stress_c={result.mean_stress_c}")
print(f"E1a: stress_shift_c={result.mean_stress_shift_c}")

# Requirement 4: per-column rank-change under jitter + restricted TypeRankNorm test
X, y, event = _load_data()
study_type = X["STUDYTYPE"] if "STUDYTYPE" in X.columns else None
if study_type is not None:
    rank_changes = compute_per_column_rank_change(X, study_type, jitter=0.05)
    top_changes = sorted(rank_changes.items(), key=lambda kv: kv[1], reverse=True)[:10]
    print("\nE1a: Top 10 columns by rank-change fraction under jitter (0.05):")
    for col, frac in top_changes:
        print(f"  {col}: {frac:.4f}")

    restricted_cols = get_restricted_rank_cols(X, min_unique=20, max_mode_share=0.50)
    print(f"\nE1a: Restricted TypeRankNorm columns (>=20 uniq, mode share <50%): {len(restricted_cols)} of {len(X.select_dtypes(include='number').columns)} numeric columns")
else:
    print("\nE1a: STUDYTYPE column not found — skipping per-column rank-change analysis")
