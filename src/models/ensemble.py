"""Rank-averaged survival ensembles ported from the 0.71 baseline notebook.

Members are ranked to (0, 1] before averaging so models on different scales
(log-hazard, martingale residual, cumulative hazard) become comparable.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .cox_ridge import CoxRidge, _prep_fit as _cox_prep_fit, _prep_apply as _cox_prep_apply
from .xgb_cox import XGBCox
from .martingale import ETMart


def rank01(x) -> np.ndarray:
    """Ranks scaled to (0, 1]; ties share their average rank."""
    return pd.Series(np.asarray(x, float)).rank(method="average").values / max(len(x), 1)


class RankEnsemble:
    """Fit several survival rankers and average their within-batch ranks."""

    def __init__(self, members, weights: Optional[list[float]] = None):
        self.members = members
        self.weights = weights
        self.fitted = None

    def fit(self, X: pd.DataFrame, T, E):
        self.fitted = [m().fit(X, T, E) for m in self.members]
        return self

    def predict_members(self, X: pd.DataFrame) -> np.ndarray:
        return np.column_stack([rank01(m.predict(X)) for m in self.fitted])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        P = self.predict_members(X)
        w = np.ones(P.shape[1]) if self.weights is None else np.asarray(self.weights, float)
        return P @ (w / w.sum())


class DomainBlend:
    """Clinical domain ensemble: rank-weighted blend of Cox ridge, XGB, ET."""

    def __init__(self, core_cols, sched_cols):
        self.core_cols = core_cols
        self.sched_cols = sched_cols
        self.base = None
        self.boost = None
        self.trees = None

    def fit(self, X: pd.DataFrame, T, E):
        self.base = RankEnsemble(
            [lambda: CoxRidge(l2=1.0, cols=self.core_cols),
             lambda: XGBCox(cols=self.sched_cols),
             lambda: ETMart(cols=self.core_cols)]).fit(X, T, E)
        self.boost = [XGBCox(cols=cols, seed=seed, max_depth=d, rounds=r,
                             min_child_weight=8, reg_lambda=8.)
                      for cols, seed, d, r in
                      [(self.core_cols, 31, 2, 340),
                       (self.sched_cols, 47, 2, 400),
                       (self.sched_cols, 89, 3, 245),
                       (self.core_cols, 97, 1, 540)]]
        for b in self.boost:
            b.fit(X, T, E)
        self.trees = ETMart(cols=self.core_cols, n=450, leaf=12, mf=0.18,
                            seed=73).fit(X, T, E)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ridge, xgb0, et0 = self.base.predict_members(X).T
        bag = np.mean([rank01(b.predict(X)) for b in self.boost], axis=0)
        et = rank01(self.trees.predict(X))
        return 0.23 * ridge + 0.47 * (0.25 * xgb0 + 0.75 * bag) + 0.30 * (
            0.55 * et0 + 0.45 * et)


class PairRisk:
    """Pairwise logistic ranking on comparable pairs."""

    def __init__(self, cols: Optional[list[str]] = None):
        self.cols = cols
        self.w = None
        self.st = None

    def fit(self, X: pd.DataFrame, T, E):
        X = X[self.cols] if self.cols else X
        self.st = _cox_prep_fit(X)
        z = _cox_prep_apply(self.st, X)
        t = np.asarray(T, float)
        e = np.asarray(E, int)
        ok = ((t[:, None] < t[None, :]) |
              ((t[:, None] == t[None, :]) & (e[None, :] == 0)))
        i, j = np.where(ok & (e[:, None] == 1))

        def objective(w):
            s = z @ w
            d = s[j] - s[i]
            g = expit(d) / len(i)
            grad = np.bincount(j, g, len(t)) - np.bincount(i, g, len(t))
            return np.logaddexp(0, d).mean() + 0.75 * (w @ w), z.T @ grad + 1.5 * w

        with threadpool_limits(limits=1, user_api="blas"):
            self.w = minimize(objective, np.zeros(z.shape[1]), jac=True,
                              method="L-BFGS-B").x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.w is None:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        return _cox_prep_apply(self.st, X) @ self.w


class Panel:
    """Full ensemble panel (DomainBlend + PairRisk + CatBoost + small XGB + Mix).

    CatBoost is skipped — not installed locally.
    """

    def __init__(self, core_cols, sched_cols, clinical_cols):
        self.core_cols = core_cols
        self.sched_cols = sched_cols
        self.clinical_cols = clinical_cols
        self.v1 = None
        self.pair = None
        self.cat = None
        self.small = None

    def fit(self, X: pd.DataFrame, T, E):
        self.v1 = DomainBlend(self.core_cols, self.sched_cols).fit(X, T, E)
        self.pair = PairRisk(cols=self.core_cols).fit(X, T, E)
        self.small = XGBCox(cols=self.clinical_cols, seed=57, rounds=300,
                            max_depth=2).fit(X, T, E)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        old = 0.65 * self.v1.base.predict(X) + 0.35 * self.v1.predict(X)
        pair = rank01(self.pair.predict(X))
        small = rank01(self.small.predict(X))
        return np.column_stack([old, 0.76 * old + 0.24 * pair,
                                0.78 * old + 0.22 * small,
                                0.55 * old + 0.15 * (pair + small)])


class BlendModel:
    """Per-STUDYTYPE rank average of [baseline rank ensemble, E2c clinical-only rank ensemble].

    Wraps two :class:`RankEnsemble` models:
      - baseline: full feature set (STUDYTYPE column dropped before fitting members,
        since STUDYTYPE is used only for grouping, not as a feature)
      - e2c: clinical-only columns (``_clinical_cols``)

    ``fit(X, T, E)`` fits both rank ensembles. ``predict(X)`` returns the
    per-STUDYTYPE rank average: within each STUDYTYPE group, predictions from
    each model are ranked separately via :func:`rank01`, then the two ranks are
    averaged. If X has no STUDYTYPE column, falls back to a plain rank average.
    """

    def __init__(self, baseline_factory, e2c_factory, clinical_cols):
        self.baseline_factory = baseline_factory
        self.e2c_factory = e2c_factory
        self.clinical_cols = clinical_cols
        self.baseline = None
        self.e2c = None

    def _drop_studytype(self, X: pd.DataFrame) -> pd.DataFrame:
        if "STUDYTYPE" in X.columns:
            return X.drop(columns=["STUDYTYPE"])
        return X

    def fit(self, X: pd.DataFrame, T, E):
        self.baseline = self.baseline_factory().fit(self._drop_studytype(X), T, E)
        self.e2c = self.e2c_factory().fit(X[self.clinical_cols], T, E)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.baseline is None or self.e2c is None:
            raise ValueError("Model not fitted")
        base_pred = self.baseline.predict(self._drop_studytype(X))
        e2c_pred = self.e2c.predict(X[self.clinical_cols])
        blended = np.zeros(len(X), dtype=float)
        if "STUDYTYPE" in X.columns:
            for st in X["STUDYTYPE"].unique():
                mask = X["STUDYTYPE"] == st
                blended[mask] = (rank01(base_pred[mask]) + rank01(e2c_pred[mask])) / 2.0
        else:
            blended = (rank01(base_pred) + rank01(e2c_pred)) / 2.0
        return blended
