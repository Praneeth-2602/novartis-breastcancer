# Phase 2 & Phase 3 Summary — Novartis Breast Cancer Progression

**Date:** 2026-12-29
**Evaluation:** Paired 10×5-fold CV (`RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)`), `n=1,146` patients, `606` events, `766` complete-record (trial-like) subset.
**References:**
- Frozen Baseline (490 features): `registry_c = 0.6314`, `trial_like_c = 0.6319`
- Phase 1 E2c (115 clinical features): `pooled_registry_c = 0.6341`, `pooled_trial_c = 0.6409`, `d_base = +0.0029` (23/50 folds)

---

## Phase 2 — Feature Work (`src/features/phase2.py`)

Added one literature-driven feature family at a time on top of E2c clinical columns:

| Experiment | Added Cols | Pooled Reg C | Pooled Trial C | Δ vs E2c (wins/50) | Δ vs Base | Kept |
|------------|-----------|--------------|----------------|--------------------|-----------|------|
| `clinical_risk_score_v2` (standalone) | — | 0.5878 | 0.5888 | — | — | Shrinkage prior |
| `P2_A_prior_dur` | +12 | **0.6361** | **0.6435** | **+0.0020 (41/50)** | **+0.0050** | Yes |
| `P2_B_dx_mets` | +8 | 0.6343 | 0.6404 | +0.0005 (32/50) | +0.0035 | Yes |
| `P2_C_mets_burden` | +8 | 0.6345 | 0.6408 | +0.0007 (32/50) | +0.0037 | Yes |
| `P2_D_traj` | +18 | 0.6346 | 0.6412 | +0.0005 (26/50) | +0.0035 | Yes |
| `P2_ALL_families` (161 cols) | +46 | **0.6367** | **0.6433** | **+0.0029 (34/50)** | **+0.0058** | Yes |
| `P2_E2c+20%_risk` (shrinkage prior) | +0 | **0.6381** | **0.6441** | **+0.0038 (37/50)** | **+0.0068** | Strong prior |

**Key takeaway:** Prior systemic therapy duration/timing (`A_prior_dur`) was the strongest single feature family (+0.0020 across 41/50 folds). The simple 7-feature hand-made clinical risk score carries solid univariate signal (`0.5878`) and provides a strong shrinkage prior (+0.0038 vs E2c).

---

## Phase 3 — Model Diversity (`src/models/phase3.py`)

Evaluated on the 161-column Phase 2 clinical feature set (`E2c + A/B/C/D`):

### Single models

| Model | Pooled Reg C | Pooled Trial C | Δ vs E2c (wins/50) | Runtime |
|-------|--------------|----------------|--------------------|---------|
| `CoxRidge(l2=0.5)` | 0.6301 | 0.6384 | -0.0039 (13/50) | 5.0s |
| `XGBCox` | 0.6282 | 0.6309 | -0.0059 (16/50) | 5.8s |
| `ETMart` | 0.6254 | 0.6260 | -0.0076 (15/50) | 24.6s |
| `LGBMMart` | 0.6236 | 0.6291 | -0.0103 (10/50) | 11.9s |
| `CoxRidge(l2=0.05)` | 0.6229 | 0.6361 | -0.0111 (11/50) | 6.9s |
| `RidgeMart(alpha=150)` | 0.6213 | 0.6347 | -0.0128 (8/50) | 4.7s |
| `PseudoObsRidge` | 0.6203 | 0.6344 | -0.0130 (16/50) | 4.5s |
| `ElasticNetCox` | 0.6004 | 0.6015 | -0.0169 (10/50) | 447.5s |
| `FastStabilityCox` | 0.5811 | 0.5896 | -0.0522 (3/50) | 9945.2s |

### Diverse Rank Ensembles

| Ensemble | Pooled Reg C | Pooled Trial C | Δ vs E2c (wins/50) | Δ vs Base |
|----------|--------------|----------------|--------------------|-----------|
| `P3B_E2c_repro` | 0.6367 | 0.6433 | +0.0029 (34/50) | +0.0058 |
| `P3B_E2c+RidgeMart` | 0.6347 | 0.6435 | +0.0010 (27/50) | +0.0040 |
| `P3B_E2c+LGBM` | 0.6359 | 0.6425 | +0.0021 (35/50) | +0.0050 |
| `P3B_E2c+StabilityCox` | 0.6365 | 0.6451 | +0.0031 (32/50) | +0.0060 |
| `P3B_E2c+PseudoObs` | 0.6379 | **0.6467** | +0.0039 (32/50) | +0.0068 |
| `P3B_E2c+ENetCox` | 0.6386 | 0.6434 | +0.0048 (36/50) | +0.0078 |
| `P3B_Diverse_6` | 0.6379 | 0.6435 | +0.0044 (36/50) | +0.0073 |
| **`P3B_Diverse_All8`** | **0.6392** | **0.6474** | **+0.0056 (40/50)** | **+0.0086** |

## Notes & Next Steps (Phase 4)

- **TabPFN** was not evaluated locally in this run because `tabpfn` attempted to access `~/skrub_data` outside the sandbox and requires GPU/weights download.
- **`FastStabilityCox`** is far too slow (9,945s) and weak standalone (0.5811) for Kaggle submission — drop it for Phase 4.
- **`ElasticNetCox`** (`lifelines`) adds genuine linear/L1-L2 diversity (`+0.0019` on top of E2c in `P3B_E2c+ENetCox`), though it took ~447s for 50 folds (~9s/fold on full train — very feasible for a single Kaggle submission fit!).
- **Phase 4 ready:** Build nested-CV blend weights combining `CoxRidge`, `XGBCox`, `ETMart`, `LGBMMart`, `PseudoObsRidge`, `ElasticNetCox`, and the `clinical_risk_score_v2` shrinkage prior on the 161-column Phase 2 clinical set, package into a self-contained Kaggle notebook, and run end-to-end runtime/memory checks.
