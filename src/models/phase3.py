"""Phase 3: diverse survival model members for ensembling.

All estimators follow the repo's ``fit(X, T, E)`` / ``predict(X)`` convention
where higher predicted values indicate higher risk of earlier progression.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .cox_ridge import CoxRidge, _prep_fit, _prep_apply
from .martingale import martingale_target


class LGBMMart:
    """LightGBM regression on Nelson-Aalen martingale residuals."""

    def __init__(
        self,
        cols: Optional[list[str]] = None,
        n_estimators: int = 250,
        learning_rate: float = 0.03,
        num_leaves: int = 7,
        min_child_samples: int = 25,
        subsample: float = 0.8,
        colsample_bytree: float = 0.6,
        reg_lambda: float = 5.0,
        reg_alpha: float = 0.5,
        seed: int = 42,
    ):
        self.cols = cols
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.seed = seed
        self.m = None
        self.st: Optional[dict] = None

    def fit(self, X: pd.DataFrame, T, E):
        import lightgbm as lgb

        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        y = martingale_target(T, E)
        self.m = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            random_state=self.seed,
            n_jobs=2,
            verbose=-1,
        )
        self.m.fit(Z, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.m is None:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        return self.m.predict(_prep_apply(self.st, X))


class RidgeMart:
    """L2-regularized linear regression on Nelson-Aalen martingale residuals."""

    def __init__(self, alpha: float = 100.0, cols: Optional[list[str]] = None):
        self.alpha = alpha
        self.cols = cols
        self.m: Optional[Ridge] = None
        self.st: Optional[dict] = None

    def fit(self, X: pd.DataFrame, T, E):
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        self.m = Ridge(alpha=self.alpha).fit(Z, martingale_target(T, E))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.m is None:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        return self.m.predict(_prep_apply(self.st, X))


def fast_km_pseudo_obs(T: np.ndarray, E: np.ndarray, horizon: float) -> np.ndarray:
    """Fast vectorized leave-one-out Kaplan-Meier pseudo-observations at horizon.

    Uses the standard Nelson-Aalen / KM influence formula approximation to
    avoid O(n^2) refits when n is ~1000.
    """
    T = np.asarray(T, float)
    E = np.asarray(E, float)
    n = len(T)
    order = np.argsort(T)
    T_s, E_s = T[order], E[order]
    ut = np.unique(T_s[T_s <= horizon])

    # Standard KM survival at horizon
    s_all = 1.0
    for t in ut:
        d = E_s[T_s == t].sum()
        nr = (T_s >= t).sum()
        if nr > 0 and d > 0:
            s_all *= 1.0 - d / nr

    # Exact influence / Greenwood-type LOO contribution for each subject
    # For each event time t <= horizon, d/nr changes by:
    #   if T_i == t and E_i == 1: (d-1)/(nr-1)
    #   if T_i == t and E_i == 0: d/(nr-1)
    #   if T_i > t: d/(nr-1)
    #   if T_i < t: unchanged (d/nr)
    # Compute cumulative log-hazard deltas vectorized over unique times
    if len(ut) == 0:
        return np.ones(n, dtype=float)

    d_t = np.array([E_s[T_s == t].sum() for t in ut], dtype=float)
    nr_t = np.array([(T_s >= t).sum() for t in ut], dtype=float)
    # Only times with d_t > 0 affect KM
    nz = d_t > 0
    ut, d_t, nr_t = ut[nz], d_t[nz], nr_t[nz]
    if len(ut) == 0:
        return np.ones(n, dtype=float)

    ratio_all = np.where(nr_t > d_t, 1.0 - d_t / nr_t, 1e-12)
    log_s_all = np.sum(np.log(ratio_all))

    # For each subject i, compute log S_{-i}(horizon)
    log_s_loo = np.full(n, log_s_all, dtype=float)
    for t, d, nr, log_r in zip(ut, d_t, nr_t, np.log(ratio_all)):
        if nr <= 1:
            continue
        at_risk = T >= t
        is_evt = (T == t) & (E == 1)
        # Non-event at risk: d / (nr - 1)
        r_ne = max(1.0 - d / (nr - 1.0), 1e-12)
        # Event at t: (d - 1) / (nr - 1)
        r_ev = max(1.0 - (d - 1.0) / (nr - 1.0), 1e-12)
        ne_mask = at_risk & (~is_evt)
        log_s_loo[ne_mask] += np.log(r_ne) - log_r
        log_s_loo[is_evt] += np.log(r_ev) - log_r

    s_loo = np.exp(log_s_loo)
    return n * s_all - (n - 1) * s_loo


class PseudoObsRidge:
    """Ridge regression on LOO Kaplan-Meier pseudo-observations (multi-horizon average).

    Negates predicted survival probability so higher output = higher risk.
    """

    def __init__(
        self,
        horizons: tuple[float, ...] = (180.0, 365.0, 540.0),
        alpha: float = 200.0,
        cols: Optional[list[str]] = None,
    ):
        self.horizons = horizons
        self.alpha = alpha
        self.cols = cols
        self.models: list[Ridge] = []
        self.st: Optional[dict] = None

    def fit(self, X: pd.DataFrame, T, E):
        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        T = np.asarray(T, float)
        E = np.asarray(E, float)
        self.models = []
        for h in self.horizons:
            po = fast_km_pseudo_obs(T, E, h)
            # Target negated so higher prediction = higher risk
            m = Ridge(alpha=self.alpha).fit(Z, -po)
            self.models.append(m)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        Z = _prep_apply(self.st, X)
        return np.mean([m.predict(Z) for m in self.models], axis=0)


class ElasticNetCox:
    """Robust ElasticNet CoxPH wrapper around lifelines.CoxPHFitter.

    Uses the repo's median-impute / clip / z-score preprocessing, drops
    zero-variance columns inside each fold, and falls back gracefully to
    ``CoxRidge`` if lifelines fails to converge.
    """

    def __init__(
        self,
        penalizer: float = 0.2,
        l1_ratio: float = 0.5,
        cols: Optional[list[str]] = None,
    ):
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.cols = cols
        self.cph = None
        self.fallback: Optional[CoxRidge] = None
        self.st: Optional[dict] = None
        self.keep_idx: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, T, E):
        from lifelines import CoxPHFitter

        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        sd = Z.std(axis=0)
        self.keep_idx = np.where(sd > 1e-8)[0]
        if len(self.keep_idx) == 0:
            self.fallback = CoxRidge(l2=1.0).fit(X, T, E)
            return self
        Z_k = Z[:, self.keep_idx]
        df = pd.DataFrame(Z_k, columns=[f"f{i}" for i in range(Z_k.shape[1])])
        df["T"] = np.asarray(T, float)
        df["E"] = np.asarray(E, float)
        try:
            cph = CoxPHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
            cph.fit(df, duration_col="T", event_col="E", show_progress=False)
            self.cph = cph
        except Exception:
            self.fallback = CoxRidge(l2=max(self.penalizer, 0.5)).fit(X, T, E)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.cols] if self.cols else X
        if self.fallback is not None:
            return self.fallback.predict(X)
        Z = _prep_apply(self.st, X)[:, self.keep_idx]
        df = pd.DataFrame(Z, columns=[f"f{i}" for i in range(Z.shape[1])])
        return self.cph.predict_log_partial_hazard(df).to_numpy(dtype=float).ravel()


class FastStabilityCox:
    """DREAM / MONALEESA-style stability selection + penalized Cox refit.

    Subsamples the training fold ``n_subsamples`` times, fits an ElasticNet
    Cox model on each subsample, records which standardized features have
    nonzero weights, keeps features selected in at least ``threshold`` fraction
    of subsamples, and refits ``CoxRidge`` on the selected subset.
    """

    def __init__(
        self,
        penalizer: float = 0.2,
        l1_ratio: float = 0.8,
        n_subsamples: int = 20,
        subsample_frac: float = 0.7,
        threshold: float = 0.5,
        l2_refit: float = 1.0,
        cols: Optional[list[str]] = None,
        seed: int = 42,
    ):
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.n_subsamples = n_subsamples
        self.subsample_frac = subsample_frac
        self.threshold = threshold
        self.l2_refit = l2_refit
        self.cols = cols
        self.seed = seed
        self.st: Optional[dict] = None
        self.selected_idx_: Optional[np.ndarray] = None
        self.beta_: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, T, E):
        from lifelines import CoxPHFitter
        from scipy.optimize import minimize
        from .cox_ridge import cox_negloglik

        X = X[self.cols] if self.cols else X
        self.st = _prep_fit(X)
        Z = _prep_apply(self.st, X)
        T = np.asarray(T, float)
        E = np.asarray(E, float)
        n, p = Z.shape
        rng = np.random.default_rng(self.seed)

        counts = np.zeros(p, dtype=float)
        col_names = [f"f{i}" for i in range(p)]
        succeeded = 0
        for _ in range(self.n_subsamples):
            idx = rng.choice(n, size=max(int(n * self.subsample_frac), 20), replace=False)
            Z_s = Z[idx]
            sd = Z_s.std(axis=0)
            active = np.where(sd > 1e-8)[0]
            if len(active) == 0:
                continue
            df = pd.DataFrame(Z_s[:, active], columns=[col_names[i] for i in active])
            df["T"] = T[idx]
            df["E"] = E[idx]
            try:
                cph = CoxPHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
                cph.fit(df, duration_col="T", event_col="E", show_progress=False)
                coefs = cph.params_.values
                sel = active[np.abs(coefs) > 1e-4]
                counts[sel] += 1.0
                succeeded += 1
            except Exception:
                continue

        if succeeded > 0:
            freq = counts / succeeded
            selected = np.where(freq >= self.threshold)[0]
        else:
            selected = np.arange(p)

        # Fall back to top-10 by frequency if threshold yields too few features
        if len(selected) < 5:
            selected = np.argsort(-counts)[: min(10, p)]

        self.selected_idx_ = selected
        Z_sel = Z[:, selected]
        o = np.argsort(-T, kind="stable")
        r = minimize(
            cox_negloglik,
            np.zeros(len(selected)),
            args=(Z_sel[o], T[o], E[o], self.l2_refit),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 500},
        )
        self.beta_ = r.x
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.beta_ is None or self.selected_idx_ is None:
            raise ValueError("Model not fitted")
        X = X[self.cols] if self.cols else X
        Z = _prep_apply(self.st, X)[:, self.selected_idx_]
        return Z @ self.beta_
