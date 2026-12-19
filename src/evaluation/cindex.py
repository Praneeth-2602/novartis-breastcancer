"""Harrell's concordance index (C-index) ported from the 0.71 baseline notebook.

Vectorised, blocked O(n^2) implementation; n ~ 1e3 takes ~5 ms.
Matches lifelines.utils.concordance_index(time, -risk, event).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cindex(time_, event, risk) -> float:
    """Harrell's C exactly as lifelines.utils.concordance_index(time, -risk, event).

    Permissible pair (i, j): T_i < T_j with E_i = 1, or T_i = T_j with
    E_i = 1 and E_j = 0. A pair scores 1 if risk_i > risk_j, 0.5 on a tie.
    """
    t = np.asarray(time_, float)
    e = np.asarray(event, bool)
    r = np.asarray(risk, float)
    ti, ri = t[e], r[e]
    num = 0.0
    den = 0.0
    for s in range(0, len(ti), 512):
        a, b = ti[s:s + 512, None], ri[s:s + 512, None]
        perm = (a < t[None, :]) | ((a == t[None, :]) & ~e[None, :])
        den += perm.sum()
        num += ((b > r[None, :]) & perm).sum() + 0.5 * (
            (b == r[None, :]) & perm).sum()
    return float(num / den) if den else 0.5


def stratified_score(df_true: pd.DataFrame, pred) -> float:
    """Competition score: mean of C within each STUDYTYPE present."""
    out = []
    pred = np.asarray(pred, float)
    for _, g in df_true.groupby("STUDYTYPE"):
        out.append(cindex(g.PROGRESSDAY.values, g.PROGRESS.values,
                          pred[g.index.values]))
    return float(np.mean(out))
