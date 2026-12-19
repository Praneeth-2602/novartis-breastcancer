"""Tests for D1: Frozen baseline store (experiments/baseline/)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BASELINE_DIR = Path("experiments/baseline")
FOLDS_PATH = BASELINE_DIR / "folds.parquet"
META_PATH = BASELINE_DIR / "meta.json"

MODEL_OOF_FILES = {
    "cox_ridge": BASELINE_DIR / "oof_cox_ridge.npy",
    "xgb_cox": BASELINE_DIR / "oof_xgb_cox.npy",
    "et_mart": BASELINE_DIR / "oof_et_mart.npy",
    "rank_ensemble": BASELINE_DIR / "oof_rank_ensemble.npy",
}


def test_folds_parquet_exists_and_structure():
    """folds.parquet must exist with columns USUBJID, repeat, fold; 10 repeats x 5 folds."""
    assert FOLDS_PATH.exists(), f"{FOLDS_PATH} must exist"
    df = pd.read_parquet(FOLDS_PATH)
    assert list(df.columns) == ["USUBJID", "repeat", "fold"], (
        f"Expected columns [USUBJID, repeat, fold], got {list(df.columns)}"
    )
    assert df["repeat"].nunique() == 10, f"Expected 10 repeats, got {df['repeat'].nunique()}"
    assert df["fold"].nunique() == 5, f"Expected 5 folds, got {df['fold'].nunique()}"
    # Every patient should appear exactly once per repeat (10 rows per patient total)
    per_patient = df.groupby("USUBJID").size()
    assert (per_patient == 10).all(), "Each patient must appear once per repeat = 10 rows total"


def test_oof_files_exist_and_shape():
    """Each oof_<model>.npy must exist with shape (n_train, 10)."""
    n_patients = pd.read_parquet(FOLDS_PATH)["USUBJID"].nunique()
    for model_name, path in MODEL_OOF_FILES.items():
        assert path.exists(), f"{path} must exist"
        arr = np.load(path)
        assert arr.shape == (n_patients, 10), (
            f"{model_name}: expected shape ({n_patients}, 10), got {arr.shape}"
        )


def test_meta_json_exists_and_fields():
    """meta.json must exist with git hash, feature hash, column lists, seeds, versions, runtime."""
    import json

    assert META_PATH.exists(), f"{META_PATH} must exist"
    with META_PATH.open() as fh:
        meta = json.load(fh)
    for key in ("git_hash", "feature_hash", "n_repeats", "n_folds", "seeds", "library_versions", "runtime_s"):
        assert key in meta, f"meta.json missing key: {key}"
    assert meta["n_repeats"] == 10
    assert meta["n_folds"] == 5
    assert len(meta["seeds"]) == 10
