"""Penalized Cox core with stability selection (Phase 3).

Approach used by the DREAM prostate challenge winner and the MONALEESA study.
Fits an L1-penalized Cox model inside each fold and runs stability selection
to keep only robust features.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

try:
    from lifelines import CoxPHFitter

    _HAS_LIFELINES = True
except Exception:  # pragma: no cover - lifelines optional
    _HAS_LIFELINES = False


class PenalizedCox(BaseEstimator, RegressorMixin):
    """L1-penalized Cox proportional hazards model via lifelines.

    Exposes scikit-learn-style fit/predict so it plugs into the Phase 0 harness.
    Predict returns the linear predictor (log partial hazard); higher = higher risk.
    """

    def __init__(self, alpha: float = 0.1, l1_ratio: float = 1.0) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.feature_names_in_: list[str] = []
        self.cph_: Optional[CoxPHFitter] = None

    def fit(self, X: pd.DataFrame, y, event=None, **kwargs):
        if not _HAS_LIFELINES:
            raise ImportError("lifelines is required for PenalizedCox")
        if event is None:
            raise ValueError("PenalizedCox requires an event indicator")
        X = X.copy()
        self.feature_names_in_ = list(X.columns)
        imputer = SimpleImputer(strategy="most_frequent")
        X_imp = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
        df = X_imp.copy()
        df["duration"] = np.asarray(y, dtype=float)
        df["event"] = np.asarray(event, dtype=float)
        # NOTE: lifelines' ``alpha`` is the confidence-interval level, not the
        # regularization strength. Use ``penalizer`` for the L1/L2 penalty and
        # ``l1_ratio`` for the mix (1.0 = pure L1, matching the "penalized Cox"
        # description).
        cph = CoxPHFitter(penalizer=self.alpha, l1_ratio=self.l1_ratio)
        cph.fit(df, duration_col="duration", event_col="event")
        self.cph_ = cph
        self._imputer = imputer
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.cph_ is None:
            raise ValueError("Model not fitted")
        X = X[self.feature_names_in_].copy()
        X_imp = pd.DataFrame(self._imputer.transform(X), columns=X.columns, index=X.index)
        # log partial hazard
        return self.cph_.predict_log_partial_hazard(X_imp).to_numpy(dtype=float).ravel()


class StabilitySelectionCox(BaseEstimator, RegressorMixin):
    """Stability selection wrapper around PenalizedCox.

    Subsamples the data many times, fits PenalizedCox on each, and keeps
    features selected above a frequency threshold.
    """

    def __init__(self, alpha: float = 0.1, n_subsamples: int = 50,
                 subsample_frac: float = 0.7, threshold: float = 0.6,
                 random_state: int = 42) -> None:
        self.alpha = alpha
        self.n_subsamples = n_subsamples
        self.subsample_frac = subsample_frac
        self.threshold = threshold
        self.random_state = random_state
        self.selected_features_: list[str] = []
        self.selection_freq_: dict[str, float] = {}
        self.final_model_: Optional[PenalizedCox] = None

    def fit(self, X: pd.DataFrame, y, event=None, **kwargs):
        if event is None:
            raise ValueError("StabilitySelectionCox requires an event indicator")
        X = X.reset_index(drop=True)
        y = np.asarray(y, dtype=float)
        event = np.asarray(event, dtype=float)
        n = len(X)
        rng = np.random.default_rng(self.random_state)

        feature_names = list(X.columns)
        counts = {f: 0 for f in feature_names}

        for _ in range(self.n_subsamples):
            idx = rng.choice(n, size=int(n * self.subsample_frac), replace=False)
            X_sub = X.iloc[idx]
            y_sub = y[idx]
            e_sub = event[idx]
            model = PenalizedCox(alpha=self.alpha)
            try:
                model.fit(X_sub, y_sub, e_sub)
            except Exception:
                continue
            if model.cph_ is not None:
                # Nonzero coefficients in the Cox model
                coefs = model.cph_.params_
                for f, c in coefs.items():
                    if abs(float(c)) > 1e-9:
                        counts[f] += 1

        freq = {f: counts[f] / self.n_subsamples for f in feature_names}
        self.selection_freq_ = freq
        self.selected_features_ = [f for f, fr in freq.items() if fr >= self.threshold]

        # Refit final model on selected features only
        if self.selected_features_:
            self.final_model_ = PenalizedCox(alpha=self.alpha)
            self.final_model_.fit(X[self.selected_features_], y, event)
        else:
            self.final_model_ = PenalizedCox(alpha=self.alpha)
            self.final_model_.fit(X, y, event)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.final_model_ is None:
            raise ValueError("Model not fitted")
        return self.final_model_.predict(X)
