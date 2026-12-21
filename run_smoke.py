import warnings
warnings.filterwarnings("ignore")
from src.evaluation.experiments import run_baseline
result = run_baseline(path="/tmp/baseline_test.csv")
print(f"registry_c={result['registry_c']:.4f}")
print(f"trial_like_c={result.get('trial_like_c')}")
print(f"stress_c={result.get('stress_c')}")
