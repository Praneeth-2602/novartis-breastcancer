"""L2-penalised Cox proportional hazards model (numpy + L-BFGS).

Ported from the 0.71 baseline notebook. Does not depend on lifelines.
Risk = linear predictor; higher = higher risk.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _prep_fit(X, clip=True):
    """Median impute + missing flags for columns with >5% missing +
    1/99% clip + z-score. Returns a state dict."""
    X = X.astype(float)
    med = X.median()
    miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    Z = X.fillna(med)
    if clip:
        Z = Z.clip(lo, hi, axis=1)
    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    mu, sd = Z.mean(), Z.std().replace(0, 1)
    return {"med": med, "miss": miss, "lo": lo, "hi": hi,
            "mu": mu, "sd": sd, "clip": clip}


def _prep_apply(st, X):
    X = X.astype(float)
    Z = X.fillna(st["med"])
    if st["clip"]:
        Z = Z.clip(st["lo"], st["hi"], axis=1)
    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")],
                  axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


def cox_negloglik(beta, Z, T, E, l2):
    """Breslow negative log partial likelihood + 0.5*l2*|beta|^2, and gradient.

    Z rows sorted by time descending.
    """
    eta = Z @ beta
    eta -= eta.max()
    w = np.exp(eta)
    S0 = np.cumsum(w)
    S1 = np.cumsum(w[:, None] * Z, axis=0)
    # rows sorted desc by T; last index of each tie block
    last = np.searchsorted(-T, -T, side="right") - 1
    S0t, S1t = S0[last], S1[last]
    ll = np.sum(E * (eta - np.log(S0t)))
    grad = Z[E == 1].sum(0) - (S1t[E == 1] / S0t[E == 1, None]).sum(0)
    n = len(T)
    return -ll / n + 0.5 * l2 * beta @ beta, -grad / n + l2 * beta


class CoxRidge:
    """Penalised Cox model, own numpy + L-BFGS (no lifelines needed)."""

    def __init__(self, l2: float = 0.05, cols: Optional[list[str]] = None):
        self.l2 = l2
        self.cols = cols
        self.beta: Optional[np.ndarray] = None
        self.st: Optional[dict] = None

    def fit(self, X: pd.DataFrame, T, E=None, event=None):
        if E is None and event is not None:
            E = event
        if E is None:
            raise ValueError("CoxRidge.fit requires E (event)")
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        o = np.argsort(-np.asarray(T), kind="stable")
        Z = Z[o]
        T = np.asarray(T, float)[o]
        E = np.asarray(E, float)[o]
        r = minimize(cox_negloglik, np.zeros(Z.shape[1]),
                     args=(Z, T, E, self.l2), jac=True, method="L-BFGS-B",
                     options={"maxiter": 500})
        self.beta = r.x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.beta is None:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        return _prep_apply(self.st, X) @ self.beta
