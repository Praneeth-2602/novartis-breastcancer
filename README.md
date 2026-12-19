# Novartis Breast Cancer Progression

Plan to beat the 0.71 baseline in the Novartis Breast Cancer Progression Kaggle competition.

**Task.** Rank patients by risk of earlier progression using only baseline and first-99-day records (landmark at day 99).
**Metric.** Domain-stratified Harrell's C-index: mean of the C-index computed separately within STUDYTYPE 1 (trials) and STUDYTYPE 2 (real-world registry). Public leaderboard is 35% of the test set; private is 65%.
**Baseline.** The shared notebook scores ~0.71 public; its registry-only CV is ~0.625.

Prepared December 19, 2026. Competition deadline: March 18, 2027.

## Folder structure

```
data/            raw / processed / external / sample_submission
notebooks/       00_baseline / 01_eda / 02_features / 03_models / 04_blend
src/             evaluation / features / models / submission / utils
experiments/     runs / results.csv
outputs/         predictions / submissions
tests/
.claude/         CLAUDE.md
```

## Phases (see PLAN.md)

| Phase | Dates | Goal |
|---|---|---|
| 0. Evaluation harness | Dec 19 – Dec 31 | Trustworthy, low-noise comparisons |
| 1. Robustness wins | Jan 1 – Jan 14 | Per-type normalization, routing, adversarial validation |
| 2. Feature work | Jan 15 – Jan 31 | Literature-driven prior-therapy and trajectory features |
| 3. Model diversity | Feb 1 – Feb 21 | TabPFN member, penalized Cox core |
| 4. Blend and selection | Feb 22 – Mar 10 | Nested-CV blend, pick two final submissions |
| Freeze | Mar 11 – Mar 18 | Reproducibility check, runtime check, submit |

## Acceptance rule

A change is kept only if the paired delta is positive in most folds and larger than ~0.002, with no loss on the trial-like or stress scores.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Submission strategy

- Spend one or two public submissions per idea, as a sanity check only.
- Final two selections: (A) the current 0.71 notebook (or best verified variant) as the safe base; (B) the best robust variant from this plan.
- If no change clears the acceptance rule, submit the baseline as both.

## Commit rule

Before every `git commit`, verify the active `gh` account is `Praneeth-2602`:
```bash
gh auth status
```
Do not append AI attribution lines (`Co-Authored-By: ...`) to commit messages.
