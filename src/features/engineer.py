"""Feature engineering (Phase 2).

Includes:
  * per-STUDYTYPE rank-normalization of continuous features (robust to
    registry-to-trial shift, fit inside each fold),
  * prior-therapy / trajectory candidate features from the literature,
  * a small hand-made clinical risk score (shrinkage prior for type 1).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def per_studytype_rank_normalize(
    X: pd.DataFrame,
    studytype: pd.Series,
    continuous_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Rank-normalize continuous features within each STUDYTYPE.

    The metric is computed within type, so this removes cross-type shifts at no
    cost to the score. Fit the transform separately inside each type at train
    and inference time (i.e. call this on train, then apply the same learned
    ranks to test — here we compute within the passed frame, so call it fold by
    fold to avoid leakage).
    """
    X = X.copy()
    if continuous_cols is None:
        continuous_cols = X.select_dtypes(include="number").columns.tolist()
    if "STUDYTYPE" not in X.columns:
        X["STUDYTYPE"] = np.asarray(studytype)

    out = X.copy()
    for st in X["STUDYTYPE"].unique():
        mask = X["STUDYTYPE"] == st
        for col in continuous_cols:
            if col not in X.columns:
                continue
            ranked = X.loc[mask, col].rank(method="average", pct=True)
            out.loc[mask, col] = ranked
    return out


def prior_therapy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Candidate features from HR+/HER2- literature on prior systemic therapy.

    Columns are read only when present (masked codes may not expose all of
    them); missing ones are skipped gracefully.
    """
    out = pd.DataFrame(index=df.index)

    def col(*names):
        for name in names:
            if name in df.columns:
                return df[name]
        return None

    last_start = col("last_line_start", "prior_line_end", "end_day_last_line")
    last_end = col("last_line_end", "end_day_last_sys")
    if last_start is not None and last_end is not None:
        out["duration_last_sys_line"] = (last_end - last_start).clip(lower=0)

    dx_date = col("diagnosis_date", "date_diagnosis")
    mets_date = col("mets_date", "date_metastatic")
    if dx_date is not None and mets_date is not None:
        out["dx_to_mets_interval"] = (mets_date - dx_date).clip(lower=0)

    n_lines = col("n_prior_lines_mets", "num_prior_lines_metastatic")
    if n_lines is not None:
        out["n_prior_lines_mets"] = n_lines

    last_prog = col("last_line_ended_progression", "last_line_progression_flag")
    if last_prog is not None:
        out["last_line_ended_progression"] = last_prog.astype(float)

    n_sites = col("n_metastatic_sites", "num_metastatic_sites")
    if n_sites is not None:
        out["n_metastatic_sites"] = n_sites

    return out


def trajectory_features(df: pd.DataFrame) -> pd.DataFrame:
    """Early trajectory changes: ECOG worsening, weight loss, PRO trends."""
    out = pd.DataFrame(index=df.index)

    def col(*names):
        for name in names:
            if name in df.columns:
                return df[name]
        return None

    ecog_base = col("ecog_baseline", "ecog_base")
    ecog_90 = col("ecog_day90", "ecog_90d")
    if ecog_base is not None and ecog_90 is not None:
        out["ecog_worsened"] = (ecog_90 > ecog_base).astype(float)

    wt_base = col("weight_baseline", "wt_base")
    wt_90 = col("weight_day90", "wt_90d")
    if wt_base is not None and wt_90 is not None:
        out["weight_loss_pct"] = ((wt_base - wt_90) / wt_base.replace(0, np.nan)).clip(upper=1)

    return out


def clinical_risk_score(df: pd.DataFrame, weights: Optional[dict[str, float]] = None) -> pd.Series:
    """Small hand-made clinical risk score from key prognostic factors.

    Blend ~20-30% of this into type-1 predictions as a shrinkage prior (per plan).
    Default weights reflect established risk directions; calibrate on registry.
    """
    if weights is None:
        weights = {
            "liver_involvement": 1.0,
            "high_grade": 0.8,
            "ecog_ge_2": 0.6,
            "n_metastatic_sites": 0.3,
        }
    score = pd.Series(0.0, index=df.index, dtype=float)

    def col(*names):
        for name in names:
            if name in df.columns:
                return df[name]
        return None

    liver = col("liver_involvement", "visceral_liver")
    if liver is not None:
        score = score + weights.get("liver_involvement", 0.0) * liver.astype(float)

    grade = col("histological_grade", "grade_high")
    if grade is not None:
        score = score + weights.get("high_grade", 0.0) * grade.astype(float)

    ecog = col("ecog", "ecog_score")
    if ecog is not None:
        score = score + weights.get("ecog_ge_2", 0.0) * (ecog >= 2).astype(float)

    nsites = col("n_metastatic_sites", "num_metastatic_sites")
    if nsites is not None:
        score = score + weights.get("n_metastatic_sites", 0.0) * nsites.astype(float)

    return score
