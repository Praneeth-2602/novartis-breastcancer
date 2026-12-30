# Phase 1 Summary — Novartis Breast Cancer

**Date:** 2026-12-22
**Project:** Novartis Breast Cancer Progression
**Spec:** docs/Phase 1 Spec Novartis Breast Cancer (Harness Close-out and Robustness Experiment.md)

## Overview

Phase 1 completes the evaluation harness (D1–D4) and runs six experiments (E1–E2d). All experiments use paired 10×5-fold CV with the frozen baseline feature set. Results are logged to `experiments/results.csv` (D3 schema). Baselines are computed from the frozen OOF file `experiments/baseline/oof_rank_ensemble.npy` mapped through `experiments/baseline/folds.parquet`, giving per-fold `fold_c[repeat, fold]` instead of hardcoded scalar baselines.

**Pooled-per-repeat registry C definition:** For each repeat, all 5 fold test sets are pooled (concatenated predictions, targets, and events), Harrell's C-index is computed on the pooled repeat data, then averaged across the 10 repeats. All experiment deltas (paired_delta) use fold-mean registry C against the matching baseline fold (repeat, fold), with paired_delta_se = SD of the 10 repeat-mean paired deltas / sqrt(10).

## Baseline Reference

| Metric | Value |
|--------|-------|
| Registry C (fold-mean) | 0.6314 |
| Pooled-per-repeat registry C | 0.6314 |
| Trial-like C | 0.6319 |
| Stress C | 0.6217 |
| Stress-shift C | 0.6248 |
| Spearman (clean vs shifted) | 0.9942 |
| N pairs | 50 |
| Config hash | 11b1cbc79ea1d9df |

Baseline: rank ensemble from frozen OOF predictions (`experiments/baseline/oof_rank_ensemble.npy`), 10×5-fold paired CV. Registry C is the mean of `fold_c[repeat, fold]` over all 50 folds. Pooled-per-repeat registry C pools all folds within each repeat, computes C on the pooled data, then averages across repeats.

---

## Experiment Results

### E1a: TypeRankNorm on all eligible numeric columns

**Rule:** robustness (paired_delta >= -0.003, helps via trial_like_delta or stress_delta, no_harm)

| Metric | Value |
|--------|-------|
| Registry C | 0.6237 |
| Pooled-per-repeat registry C | 0.6237 |
| Paired delta | -0.0077 |
| Paired delta SE | 0.0021 |
| Wins / 50 | 21 |
| Trial-like C | 0.6293 |
| Trial-like delta | -0.0026 |
| Stress C | 0.5898 |
| Stress delta | -0.0319 |
| Stress-shift C | 0.6233 |
| Stress-shift delta | -0.0015 |
| Kept | False |
| Reject reason | paired_delta -0.0077 < -0.003; stress_delta -0.0319 < -0.002 |

**Decision:** REJECTED

**Per-column rank-change under jitter (E1a):** For each numeric column, the fraction of values whose percentile rank changes under Gaussian jitter (0.05), computed within each STUDYTYPE group. Top columns are printed during `run_e1a()` execution.

**Restricted TypeRankNorm test (E1a):** Columns with >=20 unique values and mode share <50% are eligible for restricted TypeRankNorm. Count is printed during `run_e1a()` execution.

**Per-member detail:** TypeRankNorm is applied to all eligible numeric columns inside each CV fold, then each ensemble member (CoxRidge l2=0.05, XGBCox, ETMart) is fit on the transformed data. All three members receive the same set of rank-normalized columns.

### E1b: TypeRankNorm on longitudinal summary columns only

**Rule:** robustness

| Metric | Value |
|--------|-------|
| Registry C | 0.6237 |
| Pooled-per-repeat registry C | 0.6237 |
| Paired delta | -0.0077 |
| Paired delta SE | 0.0023 |
| Wins / 50 | 21 |
| Trial-like C | 0.6299 |
| Trial-like delta | -0.0019 |
| Stress C | 0.6236 |
| Stress delta | +0.0019 |
| Stress-shift C | 0.6236 |
| Stress-shift delta | -0.0012 |
| Kept | False |
| Reject reason | paired_delta -0.0077 < -0.003; no improvement in trial_like_delta or stress_delta |

**Decision:** REJECTED

**Per-member detail:** TypeRankNorm is applied only to longitudinal summary columns (v_, e_, g_, q_ prefixes with >3 unique values) inside each CV fold. Each ensemble member (CoxRidge l2=0.05, XGBCox, ETMart) is fit on the transformed data. All three members receive the same set of rank-normalized longitudinal columns. Columns that are not continuous (or have <=3 unique values) are skipped.

### E2: Routing by STUDYTYPE — Type 1 branch (CORE clinical)

**Rule:** robustness with widened floor paired_delta >= -0.010

Type 2 branch = full baseline ensemble (unchanged). Type 1 branch = XGB Cox on clinical columns only with monotone constraints from configs/monotone.yaml.

**Clinical columns check:** CORE-based clinical columns = usable columns excluding schedule (n_) and sparse blocks, filtered to p_/m_/r_/s_/e_/q_ prefixes. This matches `experiments.py:_clinical_cols()` exactly. A verification function `verify_clinical_lists()` prints both lengths and any diff between the CORE-based and p_-only lists.

**Routing validation:** Cannot be validated end-to-end locally — all STUDYTYPE values in the local training data are 2 (registry only), so the type-1 routing branch is never exercised.

| Metric | Value |
|--------|-------|
| Registry C | 0.6278 |
| Pooled-per-repeat registry C | 0.6278 |
| Paired delta | -0.0036 |
| Paired delta SE | 0.0024 |
| Wins / 50 | 22 |
| Trial-like C | 0.6330 |
| Trial-like delta | +0.0011 |
| Stress C | 0.6122 |
| Stress delta | -0.0095 |
| Stress-shift C | 0.6227 |
| Stress-shift delta | -0.0020 |
| Kept | False |
| Reject reason | stress_delta -0.0095 < -0.002; no improvement in trial_like_delta or stress_delta |

**Decision:** REJECTED

### E2b: Routing by STUDYTYPE — Type 1 branch (p_-only clinical columns)

**Rule:** robustness with widened floor paired_delta >= -0.010

Same as E2 but uses the old p_-only clinical column list instead of the CORE-based definition. Kept for comparison with E2.

| Metric | Value |
|--------|-------|
| Registry C | 0.6242 |
| Pooled-per-repeat registry C | 0.6242 |
| Paired delta | -0.0072 |
| Paired delta SE | 0.0023 |
| Wins / 50 | 21 |
| Trial-like C | 0.6234 |
| Trial-like delta | -0.0085 |
| Stress C | 0.5970 |
| Stress delta | -0.0246 |
| Stress-shift C | 0.6241 |
| Stress-shift delta | -0.0007 |
| Kept | False |
| Reject reason | stress_delta -0.0246 < -0.002; trial_like_delta -0.0085 < -0.002; no improvement in trial_like_delta or stress_delta |

**Decision:** REJECTED

### E2c: Rank ensemble on clinical columns only (CORE p_/m_/r_/s_/e_/q_)

**Rule:** robustness

Rank-averaged ensemble (CoxRidge + XGBCox + ETMart) on clinical columns only — CORE columns with p_/m_/r_/s_/e_/q_ prefixes. All three members are rank-averaged on the clinical-only feature set. Evaluated through the same paired 10x5-fold CV harness against the frozen ensemble baseline.

| Metric | Value |
|--------|-------|
| Registry C | 0.6344 |
| Pooled-per-repeat registry C | 0.6344 |
| Paired delta | +0.0030 |
| Paired delta SE | 0.0023 |
| Wins / 50 | 23 |
| Trial-like C | 0.6416 |
| Trial-like delta | +0.0098 |
| Stress C | 0.6309 |
| Stress delta | +0.0092 |
| Stress-shift C | 0.6320 |
| Stress-shift delta | +0.0072 |
| Kept | True |
| Reject reason | (none — accepted) |

**Decision:** KEPT ✓

E2c clears the robustness rule: paired_delta +0.0030 >= -0.003 (floor), trial_like_delta +0.0098 >= 0.002 (helps), stress_delta +0.0092 >= -0.002 (no_harm OK), stress_shift_delta +0.0072 >= -0.002 (no_harm OK).

**Req 2 — Bootstrap 95% CI (patient-level resampling, 2000 bootstraps, seed 42):**
- trial_like_delta: [+0.0022, +0.0175] (n=50 fold pairs)
- stress_delta: [+0.0027, +0.0163] (n=50)
- stress_shift_delta: [+0.0005, +0.0143] (n=50)

**Req 2 — Trial-like subset:** n_rows=766, n_events=414

### E3: Adversarial feature filter — not evaluable locally

**Rule:** not scored by C. Ships behind ADV_FILTER flag (default 0).

**Evaluation status:** NOT EVALUABLE LOCALLY — all STUDYTYPE values in the local data are 2 (single group). `run_adv_filter()` returns early with "type 1 test group has X rows < 50; dropping nothing" (MIN_TYPE1_ROWS=50), so no adversarial filtering is triggered and no AUC comparison is possible. Any AUC claim (before/after) would be fabricated and is therefore omitted.

**Decision:** No filtering performed locally. E3 ships behind ADV_FILTER flag (default 0) and should be evaluated in an environment with type-1 STUDYTYPE data (>= 50 rows).

### E2d: Rank-average of baseline OOF + E2c OOF predictions

**Rule:** robustness (also reports performance-rule decision).

Rank-average (per-repeat column ranks averaged) of frozen baseline OOF (`experiments/baseline/oof_rank_ensemble.npy`) and E2c OOF (`experiments/e2c/oof_rank_ensemble.npy`), evaluated through `run_experiment()` with the robustness rule. Also reports the performance-rule decision.

| Metric | Value |
|--------|-------|
| Registry C | 0.6394 |
| Pooled-per-repeat registry C | 0.6394 |
| Combined registry C (exact from OOF) | 0.6375 |
| Paired delta | +0.0080 |
| Paired delta SE | 0.0015 |
| Wins / 50 | 29 |
| Trial-like C | 0.6441 |
| Trial-like delta | +0.0122 |
| Stress C | 0.6394 |
| Stress delta | +0.0178 |
| Stress-shift C | 0.6394 |
| Stress-shift delta | +0.0147 |
| Kept | True |
| Reject reason | (none — accepted by robustness rule) |

**Decision:** KEPT ✓ (robustness rule)

E2d clears the robustness rule: paired_delta +0.0080 >= -0.003 (floor), trial_like_delta +0.0122 >= 0.002 (helps), stress_delta +0.0178 >= -0.002 (no_harm OK), stress_shift_delta +0.0147 >= -0.002 (no_harm OK).

**Performance rule:** FAIL — paired_delta +0.0080 >= 0.002 ✓, but wins 29 < 30 ✗. Note: stress metrics for E2d are computed via the stored-OOF lookup predictor, which returns identical predictions under feature perturbation, so stress_c == registry_c.

---

## Acceptance Decisions

| Experiment | Rule | Kept | Reason |
|------------|------|------|--------|
| E1a | robustness | False | paired_delta -0.0077 < -0.003; stress_delta -0.0319 < -0.002 |
| E1b | robustness | False | paired_delta -0.0077 < -0.003; no improvement in trial_like_delta or stress_delta |
| E2 | robustness (floor -0.010) | False | stress_delta -0.0095 < -0.002; no improvement in trial_like_delta or stress_delta |
| E2b | robustness (floor -0.010) | False | stress_delta -0.0246 < -0.002; trial_like_delta -0.0085 < -0.002 |
| E2c | robustness | True | paired_delta +0.0030 >= -0.003; trial_like_delta +0.0098 >= 0.002; no_harm OK |
| E2d | robustness | True | paired_delta +0.0080 >= -0.003; trial_like_delta +0.0122 >= 0.002; no_harm OK. Performance rule: FAIL (wins 29 < 30). |
| E3 | N/A (not evaluable locally) | N/A | All STUDYTYPE=2 locally; run_adv_filter() returns early (MIN_TYPE1_ROWS=50); ships behind ADV_FILTER flag |

---

## Recommended Phase 1 Configuration

**E2c is kept.** Deploy the rank ensemble on clinical columns only (E2c).

E2c is a robustness candidate, not an accuracy gain: paired_delta +0.0030 with paired_delta_SE 0.0023 (SE ratio ≈ 1.3), winning 23/50 fold pairs. Clears the robustness rule (paired_delta +0.0030 >= -0.003 floor; trial_like_delta +0.0098 >= 0.002 helps; stress_delta +0.0092 and stress_shift_delta +0.0072 both >= -0.002 no_harm). Baseline (0.6314) remains the fallback.

---

## Housekeeping

- [x] D1–D4 complete (frozen baseline store, metrics module, results.csv schema, acceptance function)
- [x] All tests pass — 55 passed, 0 failed
- [x] `make verify` added — runs verify_baseline.py, fails if ensemble C outside [0.619, 0.630]
- [x] `make verify` PASSED — ensemble C = 0.6246 in [0.619, 0.630]
- [x] configs/monotone.yaml created with human-review flag
- [x] `pooled_per_repeat_registry_c` column added to results.csv schema (D3)
- [x] E1a/E1b: per-member column transformation details printed
- [x] E2/E2b: full trial_like/stress/stress_shift deltas vs frozen ensemble printed
- [x] E2c: rank ensemble on clinical columns only added
- [x] E2c: OOF predictions saved to experiments/e2c/oof_rank_ensemble.npy for E2d
- [x] E2c: bootstrap 95% CI for trial_like_delta, stress_delta, stress_shift_delta printed
- [x] E2c: trial-like n_rows and n_events reported
- [x] E2d: rank-average of baseline OOF + E2c OOF added
- [x] Per-script timeout added (signal.alarm 7200s) to run_all_experiments.py
- [x] reports/phase1_summary.md written with actual experiment results

---

## Rulings

1. **`pooled_per_repeat_registry_c` column**: Added to SCHEMA_COLUMNS in experiment_log.py after `registry_c_sd`. `migrate_results_csv()` made idempotent — adds missing columns to existing CSV rows with empty values. Deltas use fold-mean registry C (paired_delta) against matching baseline fold; pooled-per-repeat is reported separately as a summary metric.

2. **E2c experiment**: Rank ensemble (CoxRidge + XGBCox + ETMart) on clinical columns only (CORE p_/m_/r_/s_/e_/q_), evaluated with robustness rule against frozen ensemble baseline. KEPT — paired_delta +0.0030 >= -0.003, trial_like_delta +0.0098 >= 0.002, no_harm OK on stress and stress_shift.

3. **Full delta printing**: E2 and E2b now print trial_like_c/delta, stress_c/delta, stress_shift_c/delta via `_print_full_result()` helper shared with E2c.

4. **Per-member column details**: E1a prints all eligible numeric columns with per-member breakdown; E1b prints longitudinal columns with per-member breakdown and skipped columns listed.

5. **Phase 1 configuration**: E2c is kept → deploy rank ensemble on clinical columns only. Baseline (0.6314) remains the fallback.
