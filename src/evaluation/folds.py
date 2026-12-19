"""Cross-validation infrastructure ported from the 0.71 baseline notebook.

Repeated stratified 5-fold CV on event x time-quartile bins, with a
simulated trial-shift stress test.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .cindex import cindex


def make_folds(T, E, k: int = 5, repeats: int = 5, seed: int = 0):
    """Repeated stratified K-fold on event x time-quartile bins.

    Returns a list of (repeat, train_idx, valid_idx).
    """
    T = np.asarray(T)
    E = np.asarray(E)
    q = np.searchsorted(np.quantile(T, [0.25, 0.5, 0.75]), T, side="right")
    strata = E * 4 + q
    out = []
    for r in range(repeats):
        rng = np.random.default_rng(seed + r)
        fold = np.empty(len(T), int)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            rng.shuffle(idx)
            fold[idx] = (np.arange(len(idx)) + rng.integers(k)) % k
        for f in range(k):
            out.append((r, np.where(fold != f)[0], np.where(fold == f)[0]))
    return out


def trial_like_mask(F: pd.DataFrame) -> np.ndarray:
    """Patients with vitals, ECOG, ECG and QoL records — trial completeness."""
    need = [c for c in ("n_VS", "n_ECOG", "n_ECG", "n_QS1") if c in F.columns]
    if not need:
        return np.ones(len(F), dtype=bool)
    return (F[need] > 0).all(axis=1).values


def trial_shift(Fv: pd.DataFrame, Ftr: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Simulated STUDYTYPE 1 conditions on a validation frame (stress test).

    Schedule counts set to a protocol-like constant (train 90th percentile)
    and has-table flags on; recording-sensitive counts inflated by Poisson
    noise (trials record conmeds, history and AEs exhaustively).
    """
    rng = np.random.default_rng(seed)
    X = Fv.copy()
    for c in [c for c in X.columns if c.startswith("n_")]:
        X[c] = np.nanquantile(Ftr[c].values, 0.9)
    for c in ("SAECOUNT", "CTCCOUNT", "MHCOUNT", "CMCOUNT"):
        if c in X.columns:
            lam = max(float(np.nanmean(Ftr[c].values)), 0.5)
            X[c] = X[c] + rng.poisson(lam, len(X))
    return X


def run_cv(make_model, F: pd.DataFrame, T, E, folds,
           stress: bool = True, verbose: bool = False) -> dict:
    """Fit make_model() on each training split, score Harrell's C on each
    validation split. Returns dict with per-fold C, mean/SE over repeat
    means, OOF risk per repeat, stress C."""
    T = np.asarray(T, float)
    E = np.asarray(E, int)
    tl = trial_like_mask(F)
    reps = sorted(set(r for r, _, _ in folds))
    oof = np.full((len(reps), len(T)), np.nan)
    cs, ss, sb = [], [], []
    for r, tr, va in folds:
        m = make_model()
        m.fit(F.iloc[tr], T[tr], E[tr])
        p = m.predict(F.iloc[va])
        oof[reps.index(r), va] = p
        cs.append((r, cindex(T[va], E[va], p)))
        if stress:
            v2 = va[tl[va]]
            if len(v2) > 1:
                p2 = m.predict(trial_shift(F.iloc[v2], F.iloc[tr],
                                           seed=r * 100 + len(cs)))
                ss.append((r, cindex(T[v2], E[v2], p2)))
                sb.append((r, cindex(T[v2], E[v2], p[tl[va]])))
            else:
                ss.append((r, np.nan))
                sb.append((r, np.nan))

    def agg(lst):
        if not lst:
            return np.nan, np.nan
        by = pd.DataFrame(lst, columns=["r", "c"]).groupby("r").c.mean()
        return float(by.mean()), float(by.std(ddof=1) / np.sqrt(len(by))) \
            if len(by) > 1 else (float(by.mean()), np.nan)

    res = {"c": agg(cs), "stress": agg(ss), "stress_base": agg(sb),
           "fold_c": [c for _, c in cs], "oof": oof}
    res["oof_c"] = float(np.mean([cindex(T, E, o)
                                  for o in oof if not np.isnan(o).all()]))
    return res
