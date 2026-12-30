"""Run E1a, E1b, E2, E2b experiments against the frozen ensemble baseline.

Usage: python3 run_all_experiments.py
"""

import warnings
warnings.filterwarnings("ignore")

import signal

signal.alarm(7200)  # per-script timeout: 2 hours

from src.evaluation.experiments import (
    load_baseline_scores,
    run_e1a,
    run_e1b,
    run_e2,
    run_e2b,
    run_e2c,
    run_e2d,
)


def main():
    baseline_scores = load_baseline_scores()
    print(f"Loaded baseline: registry_c={baseline_scores['registry_c']:.4f}")
    print(f"  trial_like_c={baseline_scores.get('trial_like_c')}")
    print(f"  stress_c={baseline_scores.get('stress_c')}")
    print(f"  stress_shift_c={baseline_scores.get('stress_shift_c')}")
    print(f"  n_pairs={baseline_scores.get('n_pairs')}")
    print(f"  config_hash={baseline_scores.get('config_hash')}")
    print()

    print("=" * 60)
    print("Running E1a: TypeRankNorm on all eligible numeric columns")
    print("=" * 60)
    result_e1a = run_e1a(baseline_scores=baseline_scores)
    print()

    print("=" * 60)
    print("Running E1b: TypeRankNorm on longitudinal summary columns")
    print("=" * 60)
    result_e1b = run_e1b(baseline_scores=baseline_scores)
    print()

    print("=" * 60)
    print("Running E2: Routing by STUDYTYPE — Type 1 branch (CORE clinical)")
    print("=" * 60)
    result_e2 = run_e2(baseline_scores=baseline_scores)
    print()

    print("=" * 60)
    print("Running E2b: Routing by STUDYTYPE — Type 1 branch (p_-only clinical)")
    print("=" * 60)
    result_e2b = run_e2b(baseline_scores=baseline_scores)
    print()

    print("=" * 60)
    print("Running E2c: Rank ensemble on clinical columns only")
    print("=" * 60)
    result_e2c = run_e2c(baseline_scores=baseline_scores)
    print()

    print("=" * 60)
    print("Running E2d: Rank-average of baseline OOF + E2c OOF")
    print("=" * 60)
    result_e2d = run_e2d(baseline_scores=baseline_scores)
    print()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for label, r in [
        ("E1a", result_e1a),
        ("E1b", result_e1b),
        ("E2", result_e2),
        ("E2b", result_e2b),
        ("E2c", result_e2c),
        ("E2d", result_e2d),
    ]:
        print(f"\n{label}:")
        print(f"  registry_c={r.mean_registry_c:.4f}")
        print(f"  registry_c_sd={r.registry_c_sd:.4f}" if r.registry_c_sd is not None else "  registry_c_sd=None")
        print(f"  n_pairs={r.n_pairs}")
        print(f"  paired_delta={r.paired_delta_mean:+.4f}" if r.paired_delta_mean is not None else "  paired_delta=None")
        print(f"  paired_delta_se={r.paired_delta_se:.4f}" if r.paired_delta_se is not None else "  paired_delta_se=None")
        print(f"  wins={r.wins_out_of_folds}")
        print(f"  kept={r.kept}")
        print(f"  trial_like_c={r.mean_trial_like_c:.4f}" if r.mean_trial_like_c is not None else "  trial_like_c=None")
        print(f"  stress_c={r.mean_stress_c:.4f}" if r.mean_stress_c is not None else "  stress_c=None")
        print(f"  stress_shift_c={r.mean_stress_shift_c:.4f}" if r.mean_stress_shift_c is not None else "  stress_shift_c=None")
        print(f"  spearman(clean, shifted)={r.mean_spearman_clean_shifted:.4f}" if r.mean_spearman_clean_shifted is not None else "  spearman=None")
        print(f"  cols_used={r.mean_cols_used:.1f}" if r.mean_cols_used is not None else "  cols_used=None")


if __name__ == "__main__":
    main()
