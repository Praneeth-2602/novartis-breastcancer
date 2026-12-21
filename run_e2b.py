import warnings
warnings.filterwarnings("ignore")

import signal

signal.alarm(1800)  # per-script timeout: 30 minutes

from src.evaluation.experiments import run_e2b

result = run_e2b(path="experiments/results.csv")
print(f"E2b: registry_c={result.mean_registry_c:.4f}")
print(f"E2b: pooled_per_repeat_registry_c={result.pooled_per_repeat_registry_c:.4f}")
print(f"E2b: paired_delta={result.paired_delta_mean:+.4f}")
if result.paired_delta_se is not None:
    print(f"E2b: paired_delta_se={result.paired_delta_se:.4f}")
print(f"E2b: wins={result.wins_out_of_folds}")
print(f"E2b: kept={result.kept}")
print(f"E2b: trial_like_c={result.mean_trial_like_c}")
print(f"E2b: stress_c={result.mean_stress_c}")
print(f"E2b: stress_shift_c={result.mean_stress_shift_c}")
