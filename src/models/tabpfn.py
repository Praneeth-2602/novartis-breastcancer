"""TabPFN member (Phase 3).

Regresses the martingale residual, or leave-one-out Kaplan-Meier pseudo-
observations at a few horizons, with TabPFN regression. Uses 40-60 selected
features chosen inside each fold; runs on GPU, 3-5 seeds; pins the weights
version.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

try:
    from tabpfn import TabPFNRegressor

    _HAS_TABPFN = True
except Exception:  # pragma: no cover - TabPFN optional / GPU-gated
    _HAS_TABPFN = False


def km_pseudo_observations(duration: np.ndarray, event: np.ndarray,
                           horizon: float) -> np.ndarray:
    """Leave-one-out Kaplan-Meier pseudo-observations at a given horizon.

    Pseudo-observation for subject i: n * S(t*) - (n-1) * S_{-i}(t*),
    where S is the Kaplan-Meier survival estimate at the horizon.
    """
    from lifelines import KaplanMeierFitter

    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=float)
    n = len(duration)
    kmf = KaplanMeierFitter()
    kmf.fit(duration, event_observed=event)
    S_all = kmf.predict(horizon)
    pseudo = np.empty(n, dtype=float)
    for i in range(n):
        mask = np.arange(n) != i
        kmf_i = KaplanMeierFitter()
        kmf_i.fit(duration[mask], event_observed=event[mask])
        S_i = kmf_i.predict(horizon)
        pseudo[i] = n * S_all - (n - 1) * S_i
    return pseudo


class TabPFNSurvival(BaseEstimator, RegressorMixin):
    """TabPFN regression over pseudo-observations at one horizon.

    predict returns expected survival probability at the horizon (higher =
    lower risk). To rank by risk, negate predictions.
    """

    def __init__(self, horizon: float = 365.0, n_estimators: int = 8,
                 random_state: int = 0, device: str = "cpu",
                 max_features: Optional[int] = None) -> None:
        if not _HAS_TABPFN:
            raise ImportError("tabpfn is required for TabPFNSurvival")
        self.horizon = horizon
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.device = device
        self.max_features = max_features
        self.model_: Optional[TabPFNRegressor] = None
        self.feature_names_in_: list[str] = []

    def fit(self, X: pd.DataFrame, y, event=None, **kwargs):
        if event is None:
            raise ValueError("TabPFNSurvival requires an event indicator")
        X = X.reset_index(drop=True)
        duration = np.asarray(y, dtype=float)
        event = np.asarray(event, dtype=float)
        target = km_pseudo_observations(duration, event, self.horizon)
        self.feature_names_in_ = list(X.columns)
        X_fit = X[self.feature_names_in_]
        if self.max_features is not None and len(self.feature_names_in_) > self.max_features:
            # Select top features by univariate correlation with target
            corr = X_fit.apply(lambda c: c.corr(pd.Series(target))).abs()
            keep = corr.nlargest(self.max_features).index.tolist()
            self.feature_names_in_ = keep
            X_fit = X_fit[keep]
        self.model_ = TabPFNRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            device=self.device,
        )
        self.model_.fit(X_fit, target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("Model not fitted")
        X = X[self.feature_names_in_]
        return self.model_.predict(X).ravel()
