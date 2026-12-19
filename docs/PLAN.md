# Novartis Breast Cancer Progression: Plan to Beat the 0.71 Baseline

Prepared December 19, 2026. Competition deadline: March 18, 2027 (about 13 weeks).

## 1. Situation

**Task.** Rank patients by risk of earlier progression using only baseline and first-99-day records (landmark at day 99).

**Metric.** Domain-stratified Harrell's C-index: the mean of the C-index computed separately within STUDYTYPE 1 (trials) and STUDYTYPE 2 (real-world registry). Public leaderboard is 35% of the test set; private is 65%.

**The core difficulty.** All 1,146 training rows are STUDYTYPE 2. Half of the score comes from trial patients with no labeled training data. The local test file has only 6 synthetic rows, so no trial-type validation exists locally.

**Baseline.** The shared notebook scores 0.71 public, and about 500 members share that score. Its own registry-only cross-validation is about 0.625 (single models 0.614 to 0.621, rank ensemble 0.625, selected panel member 0.627). If the public 0.71 is the average of the two types, the trial half is scoring much higher than the registry half. That is an inference, and the public subset is noisy.

**What this means.**
- A tie at 0.71 mostly reflects many people running the same notebook, not a ceiling.
- Public differences of a point or two are noise. The private split will reshuffle the ties.
- Real gains will be small (thousandths, maybe 0.01). Treat any large public jump with suspicion.
- The best bet for the private score is a model that is robust to the registry-to-trial shift.

## 2. Principles

1. Nothing is accepted without a consistent paired gain in repeated cross-validation.
2. The public leaderboard is a sanity check, never a tuning target.
3. Robustness to study-type shift beats registry-only gains.
4. One change at a time, logged in an experiment table.
5. Keep the 0.71 notebook as the safe fallback throughout.

## 3. Timeline and phases

| Phase | Dates | Goal |
| --- | --- | --- |
| 0. Evaluation harness | Dec 19 to Dec 31 | Trustworthy, low-noise comparisons |
| 1. Robustness wins | Jan 1 to Jan 14 | Per-type normalization, routing, adversarial validation |
| 2. Feature work | Jan 15 to Jan 31 | Literature-driven prior-therapy and trajectory features |
| 3. Model diversity | Feb 1 to Feb 21 | TabPFN member, penalized Cox core |
| 4. Blend and selection | Feb 22 to Mar 10 | Nested-CV blend, pick two final submissions |
| Freeze | Mar 11 to Mar 18 | Reproducibility check, runtime check, submit |

### Phase 0: Evaluation harness

- Wrap the existing Panel code so every experiment runs through one function.
- Use 10 repeats of 5-fold CV (the baseline uses 3). Report mean C, standard error, and the paired fold delta versus the baseline.
- Report two scores for every run: full registry C, and C on the trial-like subset the notebook already masks (complete records, restricted profile).
- Keep the stress test that simulates trial-style recording changes.
- Log every run in a table: idea, change, registry C, trial-like C, stress C, paired delta, wins out of folds, runtime.
- **Acceptance rule:** a change is kept only if the paired delta is positive in most folds and larger than about 0.002, with no loss on the trial-like or stress scores.

### Phase 1: Cheap robustness wins

1. **Per-STUDYTYPE rank-normalization of continuous features.** The metric is computed within type, so this removes cross-type shifts at no cost to the score. Fit the transform separately inside each type at train and inference time.
2. **Route by STUDYTYPE.** Type 2 rows can use the richer feature set, including recording-schedule features. Type 1 rows use a robust clinical model, optionally with XGBoost monotone constraints on well-established risk directions.
3. **Adversarial validation at inference time.** Inside the Kaggle notebook, train a classifier to separate train from the test rows of type 1 and drop features that separate them easily. It cannot be validated locally with 6 rows, so make it automatic, conservative, and easy to switch off. Compare submissions with and without it.

### Phase 2: Feature work (test one family at a time)

Literature on HR+/HER2- advanced breast cancer points to liver involvement, histological grade, prior endocrine therapy timing, and performance status as key prognostic factors. Candidates, subject to what the masked codes allow:

- Duration of the last prior systemic line (end day minus start day).
- Interval from diagnosis or adjuvant therapy to metastatic disease.
- Number of prior lines in the metastatic setting, and whether the last line ended for progression.
- Number of metastatic sites and any decodable visceral or liver involvement.
- Early trajectory changes: ECOG worsening, early weight loss percentage, patient-reported outcome trends.

Also build a small hand-made clinical risk score from these factors. First check that it carries signal on the registry. If it does, blend a modest share (about 20 to 30%) into the type 1 predictions as a shrinkage prior.

### Phase 3: Model diversity

- **TabPFN member.** Regress the martingale residual (already computed in the notebook), or leave-one-out Kaplan-Meier pseudo-observations at a few horizons, with TabPFN regression. Use 40 to 60 selected features, selected inside each fold. Run on GPU, 3 to 5 seeds. Pin and record the weights version.
- **Penalized Cox core with stability selection**, the approach used by the DREAM prostate challenge winner and the MONALEESA study.
- **Optional:** survival-specific tabular foundation models (BinSurv, SurvPFN and similar 2026 preprints) if code is available and the license permits.

### Phase 4: Blend and selection

- Replace hand-tuned blend weights with weights learned by nested CV, or use a plain equal-weight rank average as the control.
- Keep only members that pass the acceptance rule on the trial-like and stress scores, not just registry C.
- Check total runtime and memory against the Kaggle code-competition limits, and fix seeds.

## 4. Submission strategy

- Spend one or two public submissions per idea, as a sanity check only.
- Final two selections: (A) the current 0.71 notebook, or its best verified variant, as the safe base; (B) the best robust variant from this plan.
- If no change clears the acceptance rule, submit the baseline as both. That is an acceptable outcome.

## 5. Stopping rules and risks

- If paired CV gains stay under about 0.002 after Phase 2, stop feature work and move to Phase 3.
- If TabPFN adds nothing in the blend, drop it. Do not keep it for novelty.
- Risk: overfitting to the public leaderboard. Mitigation: the acceptance rule and the cap on submissions per idea.
- Risk: a robustness step (such as adversarial validation) hurts type 2. Mitigation: routing keeps type 2 on its own model.
- Risk: runtime or memory limits in the code competition. Mitigation: test the full pipeline end to end by March 1.

## 6. Reading list

- Kaggle competition page: https://www.kaggle.com/competitions/novartis-breastcancer
- Multimodal ML prognostic factors for PFS in MONALEESA trials (medRxiv, Oct 2026): https://www.medrxiv.org/content/10.64898/2026.10.09.26364892
- Guinney et al., Prostate Cancer DREAM challenge, Lancet Oncol 2017: https://pubmed.ncbi.nlm.nih.gov/27864015/
- ePCR applied to real-world hospital registry data: https://pmc.ncbi.nlm.nih.gov/articles/PMC6223370
- Bilal et al., competition-based breast cancer prognosis modeling, PLoS Comput Biol 2013: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3649990/
- Tabular foundation models for survival (2026 preprints): arXiv 2601.22259, 2606.04564, 2605.15488, 2606.12006, 2610.22242
- Search terms not yet explored: transportability of prognostic models, covariate shift in survival analysis, domain generalization for C-index.
