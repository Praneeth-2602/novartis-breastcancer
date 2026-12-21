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


class TypeRankNorm:
    """Per-STUDYTYPE rank-normalization transformer (E1).

    Applies to numeric columns with more than 3 unique values. Skips binary,
    one-hot, and indicator columns. NaN stays NaN.

    Within each STUDYTYPE group, replaces each value by its percentile rank
    within that group's rows (average ties). Fit on the training fold, then
    transform the held-out fold separately to avoid leakage.

    If a group has fewer than ``small_group_threshold`` rows at inference,
    falls back to mapping through the training set's empirical CDF (type 2)
    and logs a warning.
    """

    def __init__(
        self,
        min_unique: int = 4,
        small_group_threshold: int = 50,
    ):
        self.min_unique = min_unique
        self.small_group_threshold = small_group_threshold
        self._continuous_cols: list[str] = []
        self._rank_maps: dict[tuple, dict[float, float]] = {}
        self._fitted = False

    def fit(self, X: pd.DataFrame, studytype: pd.Series) -> "TypeRankNorm":
        """Learn rank mappings from training data within each STUDYTYPE.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature frame.
        studytype : pd.Series
            STUDYTYPE label per row, aligned with X.
        """
        X = X.copy()
        X["_st"] = np.asarray(studytype)

        numeric_cols = [
            c for c in X.select_dtypes(include="number").columns if c != "_st"
        ]
        self._continuous_cols = []
        for col in numeric_cols:
            if X[col].nunique(dropna=True) > self.min_unique:
                self._continuous_cols.append(col)

        self._rank_maps = {}
        for st in X["_st"].unique():
            mask = X["_st"] == st
            for col in self._continuous_cols:
                vals = X.loc[mask, col].dropna()
                if len(vals) == 0:
                    continue
                ranked = vals.rank(method="average", pct=True)
                val_to_rank: dict[float, float] = {}
                for v, r in zip(vals.values, ranked.values):
                    if v not in val_to_rank:
                        val_to_rank[float(v)] = float(r)
                self._rank_maps[(st, col)] = val_to_rank

        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame, studytype: pd.Series) -> pd.DataFrame:
        """Apply learned rank mappings to X.

        Parameters
        ----------
        X : pd.DataFrame
            Feature frame to transform.
        studytype : pd.Series
            STUDYTYPE label per row, aligned with X.

        Returns
        -------
        pd.DataFrame
            Copy of X with continuous columns rank-normalized within each
            STUDYTYPE. Non-continuous columns are unchanged. NaN stays NaN.
        """
        if not self._fitted:
            raise ValueError("TypeRankNorm must be fit before transform")

        X = X.copy()
        X["_st"] = np.asarray(studytype)

        # Ensure continuous columns are float so rank assignment doesn't
        # trigger int64 -> float64 dtype warnings.
        for col in self._continuous_cols:
            if col in X.columns:
                X[col] = X[col].astype(float)

        import warnings

        for col in self._continuous_cols:
            for st in X["_st"].unique():
                mask = X["_st"] == st
                group_size = int(mask.sum())

                if group_size < self.small_group_threshold:
                    warnings.warn(
                        f"STUDYTYPE {st} has {group_size} rows, fewer than "
                        f"{self.small_group_threshold}; using training empirical "
                        f"CDF for column '{col}'",
                        stacklevel=2,
                    )
                    rank_map = self._rank_maps.get((st, col), {})
                    X.loc[mask, col] = X.loc[mask, col].astype(float).map(rank_map)
                else:
                    ranked = X.loc[mask, col].astype(float).rank(method="average", pct=True)
                    X.loc[mask, col] = ranked

        return X.drop(columns=["_st"])

    def fit_transform(
        self, X: pd.DataFrame, studytype: pd.Series
    ) -> pd.DataFrame:
        """Fit on X then transform X."""
        self.fit(X, studytype)
        return self.transform(X, studytype)


class RankNormModel:
    """Wrap a survival model with TypeRankNorm preprocessing inside CV folds.

    Fit: fit TypeRankNorm on X_train (using STUDYTYPE column for grouping),
         transform X_train, drop STUDYTYPE, fit base model.
    Predict: transform X with TypeRankNorm, drop STUDYTYPE, predict with base model.

    STUDYTYPE is used only for grouping in TypeRankNorm and is never
    passed to the base model as a feature. If X has no STUDYTYPE column,
    the base model is fit directly without rank normalization.
    """

    def __init__(self, model_factory, rank_cols=None, **trn_kw):
        self.model_factory = model_factory
        self.rank_cols = rank_cols  # None = all eligible numeric columns
        self.trn_kw = trn_kw
        self.trn: Optional[TypeRankNorm] = None
        self.model = None

    def fit(self, X, T, E=None, event=None):
        if E is None and event is not None:
            E = event
        if E is None:
            raise ValueError("RankNormModel.fit requires E (event)")
        if "STUDYTYPE" not in X.columns:
            self.model = self.model_factory().fit(X, T, E)
            return self
        studytype = X["STUDYTYPE"]
        self.trn = TypeRankNorm(**self.trn_kw)
        self.trn.fit(X, studytype)

        Xt = X.copy()
        if self.rank_cols is not None:
            cols = [c for c in self.rank_cols if c in self.trn._continuous_cols]
            self.trn._continuous_cols = cols

        Xt = self.trn.transform(Xt, studytype)
        if "STUDYTYPE" in Xt.columns:
            Xt = Xt.drop(columns=["STUDYTYPE"])

        self.model = self.model_factory().fit(Xt, T, E)
        return self

    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not fitted")
        if self.trn is None or "STUDYTYPE" not in X.columns:
            return self.model.predict(X)
        studytype = X["STUDYTYPE"]
        Xt = X.copy()
        if self.rank_cols is not None:
            cols = [c for c in self.rank_cols if c in self.trn._continuous_cols]
            self.trn._continuous_cols = cols
        Xt = self.trn.transform(Xt, studytype)
        if "STUDYTYPE" in Xt.columns:
            Xt = Xt.drop(columns=["STUDYTYPE"])
        return self.model.predict(Xt)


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
