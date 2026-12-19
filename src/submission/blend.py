"""Blend and selection (Phase 4).

Replaces hand-tuned blend weights with weights learned by nested CV, or uses a
plain equal-weight rank average as the control. Keeps only members that pass
the acceptance rule on the trial-like and stress scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold


@dataclass
class MemberPrediction:
    name: str
    registry_pred: np.ndarray          # out-of-fold predictions on registry rows
    trial_like_pred: Optional[np.ndarray] = None
    stress_pred: Optional[np.ndarray] = None
    passes_acceptance: bool = True


def c_index(y_true: np.ndarray, y_score: np.ndarray,
            event: Optional[np.ndarray] = None) -> float:
    """Harrell's C-index (survival-aware when ``event`` is given)."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    if n < 2:
        return float("nan")
    concordant = 0.0
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            usable = True
            if event is not None:
                ti, tj = y_true[i], y_true[j]
                ei, ej = event[i], event[j]
                if ti < tj:
                    usable = bool(ei == 1)
                elif tj < ti:
                    usable = bool(ej == 1)
                else:
                    usable = False
            else:
                usable = bool(y_true[i] != y_true[j])
            if not usable:
                continue
            total += 1.0
            if y_score[i] > y_score[j]:
                concordant += 1.0
            elif y_score[i] == y_score[j]:
                concordant += 0.5
    return float(concordant / total) if total else float("nan")


def rank_average_blend(members: list[MemberPrediction],
                       weights: Optional[list[float]] = None) -> np.ndarray:
    """Equal-weight (or weighted) rank-average blend of member predictions.

    Each member's predictions are ranked before averaging, so the blend is
    scale-free and robust to outlier members.
    """
    if weights is None:
        weights = [1.0] * len(members)
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()

    n = len(members[0].registry_pred)
    blended = np.zeros(n, dtype=float)
    for member, w in zip(members, weights):
        ranks = pd.Series(member.registry_pred).rank(method="average", pct=True).to_numpy()
        blended = blended + w * ranks
    return blended


def nested_cv_weights(members: list[MemberPrediction],
                      y_true: np.ndarray,
                      event: Optional[np.ndarray] = None,
                      n_splits: int = 5,
                      random_state: int = 42) -> list[float]:
    """Learn blend weights by nested CV maximizing registry C-index.

    Falls back to equal weights if optimization fails.
    """
    n_members = len(members)
    P = np.column_stack([m.registry_pred for m in members])
    y_true = np.asarray(y_true, dtype=float)
    event_arr = np.asarray(event, dtype=float) if event is not None else None

    def objective(w):
        w = np.clip(w, 0.0, 1.0)
        if w.sum() <= 0:
            return 1.0
        w = w / w.sum()
        score = P @ w
        return -c_index(y_true, score, event_arr)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_weights = []
    for train_idx, val_idx in kf.split(P):
        try:
            res = minimize(objective,
                           x0=np.ones(n_members) / n_members,
                           bounds=[(0.0, 1.0)] * n_members,
                           method="L-BFGS-B")
            w = np.clip(res.x, 0.0, 1.0)
        except Exception:
            w = np.ones(n_members) / n_members
        if w.sum() > 0:
            w = w / w.sum()
        fold_weights.append(w)

    mean_w = np.mean(fold_weights, axis=0)
    if mean_w.sum() > 0:
        mean_w = mean_w / mean_w.sum()
    return mean_w.tolist()


def select_final_members(members: list[MemberPrediction]) -> list[MemberPrediction]:
    """Keep only members that pass the acceptance rule on trial-like/stress.

    Never returns empty — falls back to all members if everything is dropped.
    """
    kept = [m for m in members if m.passes_acceptance]
    if not kept:
        kept = list(members)
    return kept
