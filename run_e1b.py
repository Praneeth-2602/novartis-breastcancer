import warnings
warnings.filterwarnings("ignore")

import signal

signal.alarm(1800)  # per-script timeout: 30 minutes

from src.evaluation.experiments import run_e1b

result = run_e1b(path="experiments/results.csv")
print(f"E1b: registry_c={result.mean_registry_c:.4f}")
print(f"E1b: pooled_per_repeat_registry_c={result.pooled_per_repeat_registry_c:.4f}")
print(f"E1b: paired_delta={result.paired_delta_mean:+.4f}")
if result.paired_delta_se is not None:
    print(f"E1b: paired_delta_se={result.paired_delta_se:.4f}")
print(f"E1b: wins={result.wins_out_of_folds}")
print(f"E1b: kept={result.kept}")
print(f"E1b: trial_like_c={result.mean_trial_like_c}")
print(f"E1b: stress_c={result.mean_stress_c}")
print(f"E1b: stress_shift_c={result.mean_stress_shift_c}")
