"""Extra-Trees regression on martingale residuals.

Ported from the 0.71 baseline notebook. Martingale residuals under the
Nelson-Aalen null model serve as a per-patient regression target; larger
values mean earlier-than-expected events, so any regressor becomes a
survival ranker.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def martingale_target(T, E) -> np.ndarray:
    """Martingale residual E - H0(T) under the Nelson-Aalen null model."""
    T = np.asarray(T, float)
    E = np.asarray(E, float)
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut])
    nrisk = np.array([(T >= t).sum() for t in ut])
    H = np.cumsum(d / nrisk)
    return E - H[np.searchsorted(ut, T)]


class ETMart:
    """Extra-trees regression on martingale residuals (median-imputed +
    missing flags)."""

    def __init__(self, cols: Optional[list[str]] = None, n: int = 500,
                 leaf: int = 20, mf: float = 0.3, seed: int = 0,
                 kind: str = "et"):
        self.cols = cols
        self.n = n
        self.leaf = leaf
        self.mf = mf
        self.seed = seed
        self.kind = kind
        self.m = None
        self.st: Optional[dict] = None

    def fit(self, X: pd.DataFrame, T, E):
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        X = X[self.cols] if self.cols else X
        X = X.astype(float)
        med = X.median()
        miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
        lo, hi = X.quantile(0.01), X.quantile(0.99)
        Z = X.fillna(med)
        Z = Z.clip(lo, hi, axis=1)
        Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")],
                      axis=1)
        mu, sd = Z.mean(), Z.std().replace(0, 1)
        self.st = {"med": med, "miss": miss, "lo": lo, "hi": hi,
                   "mu": mu, "sd": sd}
        Z = ((Z - mu) / sd).fillna(0).values
        M = ExtraTreesRegressor if self.kind == "et" else RandomForestRegressor
        self.m = M(n_estimators=self.n, min_samples_leaf=self.leaf,
                   max_features=self.mf, n_jobs=2, random_state=self.seed
                   ).fit(Z, martingale_target(T, E))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.m is None:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        X = X.astype(float)
        Z = X.fillna(self.st["med"])
        Z = Z.clip(self.st["lo"], self.st["hi"], axis=1)
        Z = pd.concat([Z, X[self.st["miss"]].isna().astype(float)
                       .add_prefix("isna_")], axis=1)
        return self.m.predict(((Z - self.st["mu"]) / self.st["sd"]).fillna(0).values)
