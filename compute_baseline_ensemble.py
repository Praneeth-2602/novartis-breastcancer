import warnings
warnings.filterwarnings("ignore")

import signal

signal.alarm(3600)  # per-script timeout: 60 minutes

import json

from src.evaluation.experiments import (
    load_baseline_scores,
    _ENSEMBLE_BASELINE_PATH,
)

data = load_baseline_scores()
print(f"Ensemble baseline computed and stored to {_ENSEMBLE_BASELINE_PATH}")
print(f"  registry_c = {data['registry_c']:.4f}")
print(f"  registry_c_sd = {data['registry_c_sd']:.4f}" if data.get('registry_c_sd') is not None else "  registry_c_sd = None")
print(f"  trial_like_c = {data['trial_like_c']:.4f}" if data.get('trial_like_c') is not None else "  trial_like_c = None")
print(f"  stress_c = {data['stress_c']:.4f}" if data.get('stress_c') is not None else "  stress_c = None")
print(f"  stress_shift_c = {data['stress_shift_c']:.4f}" if data.get('stress_shift_c') is not None else "  stress_shift_c = None")
print(f"  n_pairs = {data['n_pairs']}")
print(f"  config_hash = {data['config_hash']}")
