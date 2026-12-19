"""Data loading module for the Novartis Breast Cancer Progression project.

Loads the competition CSVs from ``data/raw/novartis-breastcancer/`` and exposes
small helpers used by both the phase notebooks and the evaluation harness.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from ..utils import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "novartis-breastcancer"

# Longitudinal (first-99-day landmark) tables shared by train and test.
LONGITUDINAL_TABLES = ["ECG", "ECOG", "PriorMED", "PriorRAD", "PriorSUR", "QS1", "QS2", "VS"]

# Target columns on train.csv.
TARGET_TIME = "PROGRESSDAY"
TARGET_EVENT = "PROGRESS"
ID_COL = "USUBJID"
STUDYTYPE_COL = "STUDYTYPE"


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / name)


def load_train() -> pd.DataFrame:
    """Load training data with target (``PROGRESS`` event / ``PROGRESSDAY`` time)."""
    return _read("train.csv")


def load_test() -> pd.DataFrame:
    """Load test data (no target)."""
    return _read("test.csv")


def load_sample_submission() -> pd.DataFrame:
    """Load the sample submission template (``USUBJID, prediction``)."""
    return _read("sample_submission.csv")


def load_longitudinal(table: str, split: str = "train") -> pd.DataFrame:
    """Load one longitudinal table from ``train/`` or ``test/``.

    Parameters
    ----------
    table : str
        One of ``ECG, ECOG, PriorMED, PriorRAD, PriorSUR, QS1, QS2, VS``.
    split : str
        ``'train'`` or ``'test'``.
    """
    if table not in LONGITUDINAL_TABLES:
        raise ValueError(f"Unknown longitudinal table: {table}")
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    return _read(f"{split}/{table}.csv")


def load_all_longitudinal(split: str = "train") -> Dict[str, pd.DataFrame]:
    """Load all longitudinal tables for a split, keyed by table name."""
    return {t: load_longitudinal(t, split) for t in LONGITUDINAL_TABLES}


__all__ = [
    "RAW_DIR",
    "LONGITUDINAL_TABLES",
    "TARGET_TIME",
    "TARGET_EVENT",
    "ID_COL",
    "STUDYTYPE_COL",
    "load_train",
    "load_test",
    "load_sample_submission",
    "load_longitudinal",
    "load_all_longitudinal",
]
