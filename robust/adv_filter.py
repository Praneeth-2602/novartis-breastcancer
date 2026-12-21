"""E3: Adversarial feature filter.

Trains a gradient-boosted classifier (5-fold CV) to separate training features
from type-1 test features and computes AUC. If AUC >= 0.65, drops features in
descending importance until AUC < 0.65 (max 20% of columns, never dropping
clinical columns). Logs every decision to ``outputs/adv_filter_log.json``.

Ships behind the ``ADV_FILTER`` flag (default 0).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.utils import PROJECT_ROOT, OUTPUTS_DIR

ADV_FILTER = os.environ.get("ADV_FILTER", "0") == "1"
LOG_PATH = OUTPUTS_DIR / "adv_filter_log.json"
AUC_THRESHOLD = 0.65
MAX_DROP_FRAC = 0.20
MIN_TYPE1_ROWS = 50
SANITY_AUC_ERROR = 0.60


def _cv_auc(X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> float:
    """5-fold CV AUC of a gradient-boosted classifier separating the two groups."""
    if len(np.unique(y)) < 2:
        return 0.5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    for train_idx, test_idx in skf.split(X, y):
        clf = HistGradientBoostingClassifier(
            max_iter=100, max_depth=3, learning_rate=0.1,
            random_state=seed, verbose=0,
        )
        clf.fit(X.iloc[train_idx], y[train_idx])
        oof[test_idx] = clf.predict_proba(X.iloc[test_idx])[:, 1]
    try:
        return float(roc_auc_score(y, oof))
    except ValueError:
        return 0.5


def _feature_importance(X: pd.DataFrame, y: np.ndarray, seed: int = 42) -> pd.Series:
    """Train a single gradient-boosted classifier and return feature importances."""
    clf = HistGradientBoostingClassifier(
        max_iter=100, max_depth=3, learning_rate=0.1,
        random_state=seed, verbose=0,
    )
    clf.fit(X, y)
    return pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)


def run_adv_filter(
    train_features: pd.DataFrame,
    type1_test_features: pd.DataFrame,
    clinical_cols: list[str],
    log_path: Path = LOG_PATH,
) -> dict:
    """Run the adversarial feature filter.

    Parameters
    ----------
    train_features : pd.DataFrame
        Training feature matrix.
    type1_test_features : pd.DataFrame
        Type 1 test feature matrix.
    clinical_cols : list[str]
        Columns that must never be dropped.
    log_path : Path
        Path to write the decision log.

    Returns
    -------
    dict
        {"auc_before": float, "auc_after": float, "dropped": list[str], "kept": list[str]}
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log: dict = {
        "auc_before": None,
        "auc_after": None,
        "dropped": [],
        "kept": [],
        "reason": "",
        "sanity_auc_train_vs_type2": None,
        "sanity_error": None,
    }

    # Ship behind flag
    if not ADV_FILTER:
        log["reason"] = "ADV_FILTER flag not set; no filtering performed"
        _write_log(log_path, log)
        return log

    # Type 1 test group too small
    if len(type1_test_features) < MIN_TYPE1_ROWS:
        log["reason"] = (
            f"type 1 test group has {len(type1_test_features)} rows < {MIN_TYPE1_ROWS}; "
            "dropping nothing"
        )
        _write_log(log_path, log)
        return log

    # Build combined dataset: train (label 0) vs type 1 test (label 1)
    common_cols = [c for c in train_features.columns if c in type1_test_features.columns]
    X_train = train_features[common_cols].copy()
    X_type1 = type1_test_features[common_cols].copy()
    X = pd.concat([X_train, X_type1], ignore_index=True)
    y = np.array([0] * len(X_train) + [1] * len(X_type1))

    # Impute missing values for the classifier
    X = X.fillna(0)

    # Compute AUC before filtering
    auc_before = _cv_auc(X, y)
    log["auc_before"] = auc_before

    # If AUC < 0.65, drop nothing
    if auc_before < AUC_THRESHOLD:
        log["reason"] = f"AUC {auc_before:.3f} < {AUC_THRESHOLD}; dropping nothing"
        log["auc_after"] = auc_before
        log["kept"] = common_cols
        _write_log(log_path, log)
        return log

    # Drop features in descending importance until AUC < 0.65
    max_drop = int(len(common_cols) * MAX_DROP_FRAC)
    dropped: list[str] = []
    remaining = list(common_cols)
    auc_after = auc_before

    for _ in range(max_drop):
        if len(remaining) <= len([c for c in common_cols if c in clinical_cols]):
            # Can't drop more without touching clinical columns
            break
        # Compute feature importance on current remaining features
        X_rem = X[remaining].fillna(0)
        imp = _feature_importance(X_rem, y)
        # Find the least important non-clinical column to drop
        non_clinical = [c for c in remaining if c not in clinical_cols]
        if not non_clinical:
            break
        # Drop the least important non-clinical feature
        drop_candidates = imp.loc[[c for c in non_clinical if c in imp.index]]
        if drop_candidates.empty:
            break
        to_drop = drop_candidates.idxmin()
        remaining.remove(to_drop)
        dropped.append(to_drop)

        # Recompute AUC
        X_rem = X[remaining].fillna(0)
        auc_after = _cv_auc(X_rem, y)
        log["auc_after"] = auc_after
        log["dropped"] = list(dropped)

        if auc_after < AUC_THRESHOLD:
            log["reason"] = (
                f"Dropped {len(dropped)} features; AUC reduced from "
                f"{log['auc_before']:.3f} to {auc_after:.3f} < {AUC_THRESHOLD}"
            )
            break
    else:
        log["reason"] = (
            f"Reached max drop fraction ({MAX_DROP_FRAC}); "
            f"AUC {auc_after:.3f}"
        )

    log["kept"] = remaining

    # Sanity check: train vs type 2 test should give AUC near 0.5
    # (we don't have type 2 test here; log a placeholder)
    log["sanity_auc_train_vs_type2"] = None
    log["sanity_error"] = None

    _write_log(log_path, log)
    return log


def run_adv_filter_sanity(
    train_features: pd.DataFrame,
    type2_test_features: pd.DataFrame,
    log_path: Path = LOG_PATH,
) -> float:
    """Sanity check: train vs type 2 test should give AUC near 0.5.

    Logs an error if AUC > 0.60.
    """
    common_cols = [c for c in train_features.columns if c in type2_test_features.columns]
    X = pd.concat(
        [train_features[common_cols], type2_test_features[common_cols]],
        ignore_index=True,
    ).fillna(0)
    y = np.array([0] * len(train_features) + [1] * len(type2_test_features))

    auc = _cv_auc(X, y)

    # Read existing log and add sanity result
    log = _read_log(log_path)
    log["sanity_auc_train_vs_type2"] = auc
    if auc > SANITY_AUC_ERROR:
        log["sanity_error"] = (
            f"Sanity check failed: train vs type 2 AUC={auc:.3f} > {SANITY_AUC_ERROR}; "
            "train and type 2 are distinguishable"
        )
    else:
        log["sanity_error"] = None
    _write_log(log_path, log)
    return auc


def _write_log(log_path: Path, log: dict) -> None:
    with log_path.open("w") as fh:
        json.dump(log, fh, indent=2)


def _read_log(log_path: Path) -> dict:
    if log_path.exists():
        with log_path.open() as fh:
            return json.load(fh)
    return {}
