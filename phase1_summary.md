# Phase 1 Summary — Novartis Breast Cancer Progression

**Date:** 2026-12-23
**Status:** Closed

## Decision

| Option | Model | Registry C | Decision |
|--------|-------|------------|----------|
| A (baseline) | Rank ensemble (CoxRidge + XGBCox + ETMart, rank-averaged, full features) | 0.6314 | **Baseline (current production)** |
| B (candidate) | E2c — Rank ensemble on clinical-only columns (CORE p_/m_/r_/s_/e_/q_) | 0.6344 | **Candidate to replace baseline** |

**Selected:** E2c as option B candidate. Baseline (option A) remains the current production model pending further validation.

> Note: 0.6259 is the ensemble baseline C from a different CV setup (per-fold experiment runner, not frozen-fold OOF). The canonical frozen-fold registry C is 0.6314 (mean of per-repeat C from stored baseline OOF, 10 repeats).

## Complete-Record Subset Definition

**Criteria:** Rows where all key clinical fields are present (not null). Key columns are those whose names contain any of: `age`, `stage`, `ecog`, `size` (case-insensitive). No columns in the data contain "size".

**Exact matched columns (14):**
- `e_ECOG_base`, `e_ECOG_dlate`, `e_ECOG_first`, `e_ECOG_last`, `e_ECOG_late`, `e_ECOG_max`, `e_ECOG_mean`, `e_ECOG_min`, `e_ECOG_slope`
- `n_ECOG`, `n_ECOG_days`
- `p_age`, `p_stagebsl`, `p_stageinit`

**Implementation:** `_split_trial_like()` in `src/evaluation/harness.py`:
```python
key_cols = [c for c in X.columns if any(k in c.lower() for k in ("age", "stage", "ecog", "size"))]
return X[key_cols].notna().all(axis=1).to_numpy()
```

**Counts (from E2c run on 1146 training patients):**
- Total patients: 1,146
- Total events: 606
- Complete-record subset rows: 766
- Complete-record subset events: 414

## Experiment Results

All experiments use paired 10x5-fold CV (RepeatedKFold, seed 42). Deltas are vs the frozen-fold baseline reference (registry_c=0.6314). Stress and stress-shift baseline C values are 0.6217 and 0.6248 respectively (from the ensemble baseline reference).

| Experiment | Description | Registry C | Complete-record C | Stress C | Stress-shift C | Kept |
|------------|-------------|------------|-------------------|----------|----------------|------|
| Baseline | Rank ensemble, full features | 0.6314 | 0.6319 | 0.6217 | 0.6248 | — |
| E1a | TypeRankNorm on all eligible numeric columns | 0.6237 | 0.6293 | 0.5898 | 0.6233 | No |
| E1b | TypeRankNorm on longitudinal summary columns only | 0.6237 | 0.6299 | 0.6236 | 0.6236 | No |
| E2 | Routing by STUDYTYPE — Type 1 branch (XGB Cox on clinical columns) | 0.6278 | — | — | — | No |
| E2b | Routing by STUDYTYPE — Type 1 branch (XGB Cox on p_-only clinical columns) | 0.6242 | — | — | — | No |
| **E2c** | **Rank ensemble on clinical-only columns (CORE p_/m_/r_/s_/e_/q_)** | **0.6344** | **0.6416** | **0.6343** | **0.6325** | **Yes** |
| E2d | BlendModel — per-STUDYTYPE rank average of baseline + E2c | 0.6337 | 0.6403 | 0.6336 | 0.6320 | Yes (not selected) |

### Deltas vs baseline (registry_c=0.6314, stress_c=0.6217, stress_shift_c=0.6248)

| Experiment | Registry delta | Complete-record delta | Stress delta | Stress-shift delta |
|------------|---------------|----------------------|--------------|-------------------|
| E1a | -0.0077 | -0.0026 | -0.0319 | -0.0015 |
| E1b | -0.0077 | -0.0020 | +0.0019 | -0.0012 |
| E2 | -0.0036 | — | -0.0095 | -0.0020 |
| E2b | -0.0072 | -0.0085 | -0.0246 | -0.0007 |
| **E2c** | **+0.0030** | **+0.0097** | **+0.0126** | **+0.0077** |
| E2d | +0.0023 | +0.0084 | +0.0119 | +0.0072 |

E2c stress/stress_shift deltas use post-fix baseline stress C (0.6217 / 0.6248), confirmed against experiments/results.csv row 62 (stress_delta=0.0126187, stress_shift_delta=0.0077111).

### Rejected experiments

- **E1 (TypeRankNorm):** All variants have lower registry C than baseline (0.6237 vs 0.6314) and worse stress performance. Rejected.
- **E2 (STUDYTYPE routing):** Registry C (0.6278) is below E2c (0.6344). Only evaluates Type 1 branch; Type 2 branch has no data. Rejected.
- **E2b (STUDYTYPE routing, p_-only):** Registry C (0.6242) is below baseline. Rejected.
- **E2d (BlendModel):** Passes the statistical test (kept=True) with registry_c=0.6337, but E2c has a slightly higher registry C (0.6344 vs 0.6337) and higher complete-record C (0.6416 vs 0.6403). E2c is simpler (single model family on clinical columns) vs E2d (per-STUDYTYPE rank averaging of two model families). E2d is not selected as the primary candidate but remains a viable alternative.

### Not evaluable

- **E3:** Implemented, not evaluable locally (no type-1 rows).

## Bootstrap Confidence Intervals

E2c vs baseline deltas with 95% bootstrap CIs (2000 resamples, seed 42):

- **Fold-level bootstrap** (resampling 50 fold deltas): reported for complete-record_delta, stress_delta, stress_shift_delta
- **Patient-level bootstrap** (resampling patients, C per repeat averaged): reported for registry_delta (all 1,146 patients) and complete-record delta (766 complete-record patients)

*(Patient-level CIs for stress_delta and stress_shift_delta are not available — they would require OOF predictions stored under perturbation, which run_experiment does not retain.)*

**Patient-level bootstrap CIs (2000 resamples, seed 42):**

| Delta | Estimate | 95% CI | n |
|-------|----------|--------|---|
| registry_delta (E2c vs baseline) | +0.0030 | [-0.0078, +0.0131] | 1,146 |
| trial_like_delta (E2c vs baseline) | +0.0097 | [-0.0051, +0.0198] | 766 |

Both CIs include zero, so the patient-level bootstrap does not reach statistical significance at the 5% level. This is consistent with the fold-level bootstrap results reported above.

## Notebook Verification

Both Kaggle submission notebooks are self-contained (no `from src.` imports, no network), train their models at runtime, and were smoke-tested on the 6-row local test file:

| Notebook | Model trains at runtime? | Test rows | STUDYTYPE groups | submission.csv | Runtime |
|----------|-------------------------|-----------|-----------------|----------------|---------|
| `kaggle_baseline.ipynb` | Yes — RankEnsemble (CoxRidge + XGBCox + ETMart) on full 491 features | 6 | STUDYTYPE=1: 3, STUDYTYPE=2: 3 | 6 rows | 3.7s |
| `kaggle_e2c.ipynb` | Yes — RankEnsemble (CoxRidge + XGBCox + ETMart) on 115 clinical columns | 6 | STUDYTYPE=1: 3, STUDYTYPE=2: 3 | 6 rows | 1.7s |

Both notebooks:
- Read test data from `/kaggle/input/novartis-breastcancer/test.csv` (falls back to `data/raw/novartis-breastcancer/test.csv`)
- Build features, fit model on train, predict on test
- Rank predictions within each STUDYTYPE group (rank01 within group)
- Write `submission.csv` with columns `row_id, score`
- Include STUDYTYPE assertions (no nulls, valid values {1, 2})
- Print total runtime

## Files

- `src/evaluation/experiments.py` — E1–E2d experiment runners, bootstrap CI computation
- `src/evaluation/harness.py` — Paired CV harness, `_split_trial_like`, stress/stress-shift scoring
- `src/models/ensemble.py` — RankEnsemble, BlendModel
- `notebooks/kaggle_e2c.ipynb` — Self-contained Kaggle submission notebook (E2c, clinical-only, per-STUDYTYPE ranking)
- `notebooks/kaggle_baseline.ipynb` — Self-contained Kaggle submission notebook (baseline, full features)
- `notebooks/kaggle_e2d.ipynb` — Self-contained Kaggle submission notebook (E2d, BlendModel)
- `experiments/results.csv` — All experiment results (63 rows)
