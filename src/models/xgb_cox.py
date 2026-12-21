"""XGBoost Cox proportional hazards model.

Ported from the 0.71 baseline notebook. Uses XGBoost's built-in
``survival:cox`` objective with negative times for censored observations.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


class XGBCox:
    """XGBoost with the Cox partial-likelihood objective; NaN handled natively."""

    def __init__(self, cols: Optional[list[str]] = None, rounds: int = 400,
                 monotone_constraints: Optional[dict[str, int]] = None,
                 **kw):
        self.cols = cols
        self.rounds = rounds
        self.monotone_constraints = monotone_constraints
        self.kw = dict(objective="survival:cox", eta=0.02, max_depth=2,
                       subsample=0.8, colsample_bynode=0.5,
                       min_child_weight=5, reg_lambda=5.0, nthread=2,
                       verbosity=0)
        self.kw.update(kw)
        self.m = None

    def fit(self, X: pd.DataFrame, T, E=None, event=None):
        if E is None and event is not None:
            E = event
        if E is None:
            raise ValueError("XGBCox.fit requires E (event)")
        import xgboost as xgb
        X = X[self.cols] if self.cols else X
        y = np.where(np.asarray(E) == 1, np.asarray(T, float),
                     -np.asarray(T, float))
        kw = dict(self.kw)
        if self.monotone_constraints is not None:
            cols = list(X.columns)
            mc = []
            for c in cols:
                mc.append(self.monotone_constraints.get(c, 0))
            kw["monotone_constraints"] = tuple(mc)
        self.m = xgb.train(kw, xgb.DMatrix(X.values, label=y),
                           self.rounds)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb
        if self.m is None:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        return self.m.predict(xgb.DMatrix(X.values), output_margin=True)
