# Phase 0 Close-out and Phase 1 Spec: Novartis Breast Cancer

Written December 20, 2026, for the coding agent. Names below (`build_features`, `run_cv`, `harness.c_index`, `CoxRidge`, `XGBCox`, `ETMart`, `RankEnsemble`, `experiments/results.csv`) come from the agent’s reports. If the repo differs, adapt the names but keep the behavior.

## 0. Scope

**In scope:** finish the evaluation harness (D1 to D4), then run three robustness experiments (E1 to E3), then write a summary.

**Out of scope:** TabPFN, new feature families (Phase 2), hyperparameter tuning, any leaderboard submission, any edit to the frozen baseline.

**Fixed reference:** the baseline is the ported 0.71-notebook pipeline. It must keep reproducing registry C of about 0.6246 (single models: Cox Ridge 0.6145, XGB Cox 0.6207, ETMart 0.6137).

## 1. Harness deliverables

### D1. Frozen baseline store

Create `experiments/baseline/` containing:

- `folds.parquet`: columns `USUBJID, repeat, fold`. Use 10 repeats of 5-fold, seeds 0 to 9, stratified on event x time-quartile. All later experiments load this file and never regenerate folds.
- `oof_<model>.npy` for each of `cox_ridge`, `xgb_cox`, `et_mart`, `rank_ensemble`. Shape `(n_train, 10)`: one out-of-fold prediction per repeat.
- `meta.json`: git hash, feature-matrix hash, column lists used by each model, seeds, library versions, runtime.

These files are read-only after creation. If the baseline code changes, create a new versioned directory and say why.

### D2. Metrics module

Implement in the harness. All C-indices are Harrell’s C with higher score meaning higher risk.

- `fold_c[repeat, fold]`: C on each held-out fold.
- `registry_c`: mean over repeats of C on that repeat’s full OOF vector. Also report `registry_c_sd` across repeats.
- `paired_delta`: mean over all 50 (repeat, fold) pairs of `fold_c(new) - fold_c(baseline)`.
- `paired_delta_se`: first average the deltas within each repeat, then take sd across the 10 repeats divided by sqrt(10).
- `wins`: number of the 50 pairs with a positive delta. Also report `n_pairs`.
- `trial_like_c`: C on OOF rows inside the notebook’s `trial_like_mask`, pooled per repeat, then averaged. Report the row count and event count, and warn if events are under 30. Also report `trial_like_delta` versus baseline.
- `stress_c` and `stress_delta`: port the notebook’s trial-shift stress test unchanged. Document in the docstring exactly what it perturbs.
- `stress_shift_c` and `stress_shift_delta` (new): in each held-out fold, add `0.25 * sd_train(x)` to a seeded random half of the numeric columns before predicting. This is a mechanism check only. Rank-based normalization is invariant to such shifts by construction, so a pass here is not evidence of a real trial gain.

### D3. results.csv schema

Keep all existing rows. Add columns, leaving old rows empty. Mark the old Phase 0 and Phase 3 placeholder rows `superseded=True`.

`run_id, timestamp, phase, idea, description, rule, config_hash, git_hash, n_repeats, n_folds, registry_c, registry_c_sd, paired_delta, paired_delta_se, wins, n_pairs, trial_like_c, trial_like_delta, stress_c, stress_delta, stress_shift_c, stress_shift_delta, runtime_s, kept, reject_reason, superseded`

Every experiment declares its `rule` before running, in its config file. The rule may not be changed after results are seen.

### D4. Acceptance function

```python
def accept(row, rule):
    tol = 0.002
    no_harm = (row.trial_like_delta >= -tol and row.stress_delta >= -tol
               and row.stress_shift_delta >= -tol)
    if rule == "performance":
        return (row.paired_delta >= 0.002 and row.wins >= 30 and no_harm)
    if rule == "robustness":
        helps = (row.trial_like_delta >= 0.002 or row.stress_delta >= 0.002)
        return (row.paired_delta >= -0.003 and helps and no_harm)
    raise ValueError(rule)
```

Set `kept` and `reject_reason` from this function only. Never set them by hand.

Keep the duplicate-member guard (all pairwise Spearman of OOF predictions below 0.999 between different experiments’ members). Fail loudly on any exception. Do not use blanket `try/except`.

## 2. Experiments

Every experiment uses the frozen folds, the full baseline feature set, and all four models plus the ensemble unless stated.

### E1. Per-STUDYTYPE rank-normalization

**Rule:** `robustness`.

**Transformer `TypeRankNorm`:**

- Applies to numeric columns with more than 3 unique values. Skip binary, one-hot, and indicator columns. NaN stays NaN.
- Within each STUDYTYPE group, replace each value by its percentile rank within that group’s rows (average ties).
- In CV, normalize the training fold by its own ranks and the held-out fold by its own ranks, as the hidden test will be normalized within its own groups.
- If a group has fewer than 50 rows at inference, fall back to mapping through the training set’s empirical CDF (type 2) and log a warning.

**Variants:**

- E1a: all eligible numeric columns.
- E1b: only the longitudinal summary columns from `_long_summary`.

**Unit tests:** invariance to monotone transforms of an input column, independence between groups, NaN preservation, and that binary columns are untouched.

### E2. Routing by STUDYTYPE

**Rule:** `robustness`, with registry tolerance widened to `paired_delta >= -0.010` for this experiment only, declared in its config because it is a deliberately simpler model.

**Design:**

- Type 2 branch: the full baseline ensemble, unchanged.
- Type 1 branch (the robust model): XGB Cox on the notebook’s `clinical` column list only, with monotone constraints from `configs/monotone.yaml`.
- `configs/monotone.yaml` lists feature, direction (+1 or -1), and a one-line clinical justification. Include only constraints that are well established and map to existing columns. Candidates: worse ECOG raises hazard, more metastatic sites raises hazard, more prior lines raises hazard, shorter prior endocrine duration raises hazard. Mark any column whose clinical meaning is uncertain as `unverified` and exclude it. Flag the file for human review.

**Evaluation:** all registry rows are type 2, so the routed model equals baseline on registry C. Evaluate the Type 1 branch on its own through the same CV, and compare its `trial_like_c`, `stress_c`, `stress_shift_c` and registry C against the baseline.

### E3. Adversarial feature filter

**Rule:** not scored by C. It ships behind the flag `ADV_FILTER` (default 0).

**Module `robust/adv_filter.py`:**

- Input: training features and the type 1 test features. Train a gradient-boosted classifier (5-fold) to separate them and compute AUC.
- If AUC < 0.65, or the type 1 test group has fewer than 50 rows, drop nothing.
- Otherwise drop features in descending importance until AUC < 0.65, up to at most 20% of columns. Never drop columns on the `clinical` list.
- Log every decision to `outputs/adv_filter_log.json`.
- Sanity check: running the same procedure on train versus type 2 test rows should give AUC near 0.5. If it is above 0.6, log an error.

**Local validation:** build a pseudo-shift by splitting training rows on visit-count quartile, hold the labels of the high-visit group, and confirm the filter drops recording-intensity features and keeps clinical columns. Write this as a test.

## 3. Housekeeping

- Deterministic seeds everywhere. Log runtime per run.
- Tests for: metrics versus `lifelines.utils.concordance_index` on toy data, `TypeRankNorm`, `accept()`, the results.csv schema, and the duplicate-member guard.
- `make verify` runs `verify_baseline.py` and fails if the ensemble registry C is outside \[0.619, 0.630\].
- After each experiment, print one table: registry\_c, paired\_delta, wins, trial\_like\_delta, stress\_delta, stress\_shift\_delta, kept.

## 4. Output

Write `reports/phase1_summary.md` with the results table, the decision for each experiment, and a recommended Phase 1 configuration. If none of E1 to E3 is accepted, state that the baseline stays.

## 5. Done when

- [ ] D1 files exist and are read-only.
- [ ] D2 metrics reproduce baseline registry C, with trial\_like and stress columns populated for the baseline row.
- [ ] results.csv has the new schema and `accept()` is the only writer of `kept`.
- [ ] E1a, E1b, E2, E3 are run and logged.
- [ ] All tests pass and `make verify` passes.
- [ ] `reports/phase1_summary.md` is written.

## 6. Schedule

- Dec 20 to Dec 31: D1 to D4 and the tests.
- Jan 1 to Jan 14: E1, E2, E3 and the summary.
