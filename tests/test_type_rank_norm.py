"""Tests for E1: TypeRankNorm per-STUDYTYPE rank-normalization."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineer import TypeRankNorm


def _make_df():
    """DataFrame with STUDYTYPE + numeric + binary columns."""
    return pd.DataFrame({
        "STUDYTYPE": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2] * 10,
        "age": [45, 52, 61, 70, 55, 48, 59, 65, 72, 50] * 10,
        "size": [2.0, 3.5, 1.8, 5.0, 2.5, 4.0, 3.2, 2.8, 4.5, 3.0] * 10,
        "er_pos": [1, 1, 0, 1, 0, 1, 0, 1, 1, 0] * 10,
        "her2_pos": [0, 1, 0, 0, 1, 0, 0, 1, 0, 1] * 10,
    })


def test_type_rank_norm_basic():
    """Within each STUDYTYPE, values replaced by percentile rank (0-1)."""
    df = _make_df()
    trn = TypeRankNorm()
    trn.fit(df, df["STUDYTYPE"])
    out = trn.transform(df, df["STUDYTYPE"])

    for st in (1, 2):
        mask = df["STUDYTYPE"] == st
        for col in ("age", "size"):
            col_vals = out.loc[mask, col].values
            # All non-null values should be in (0, 1]
            assert np.all((col_vals > 0) & (col_vals <= 1)), f"{col} rank out of range for type {st}"
            # Ranks should be monotone with original values
            orig = df.loc[mask, col].values
            order_orig = np.argsort(orig)
            order_rank = np.argsort(col_vals)
            assert np.array_equal(order_orig, order_rank), f"{col} ranks not monotone for type {st}"


def test_type_rank_norm_monotone_invariance():
    """Rank normalization is invariant to monotone transforms of a column."""
    df = _make_df()
    trn = TypeRankNorm()
    trn.fit(df, df["STUDYTYPE"])
    out1 = trn.transform(df, df["STUDYTYPE"])

    df2 = df.copy()
    df2["age"] = np.log(df2["age"])  # monotone transform
    out2 = trn.transform(df2, df2["STUDYTYPE"])

    for st in (1, 2):
        mask = df["STUDYTYPE"] == st
        np.testing.assert_array_almost_equal(
            out1.loc[mask, "age"].values, out2.loc[mask, "age"].values,
        )


def test_type_rank_norm_group_independence():
    """Ranks within a group don't depend on values in other groups."""
    df = _make_df()
    trn = TypeRankNorm()
    trn.fit(df, df["STUDYTYPE"])
    out1 = trn.transform(df, df["STUDYTYPE"])

    # Change values in group 2 only
    df2 = df.copy()
    df2.loc[df2["STUDYTYPE"] == 2, "age"] *= 100
    out2 = trn.transform(df2, df2["STUDYTYPE"])

    # Group 1 ranks should be unchanged
    mask1 = df["STUDYTYPE"] == 1
    np.testing.assert_array_almost_equal(
        out1.loc[mask1, "age"].values, out2.loc[mask1, "age"].values,
    )


def test_type_rank_norm_nan_preservation():
    """NaN values stay NaN after rank normalization."""
    df = _make_df()
    df.loc[0, "age"] = np.nan
    df.loc[5, "size"] = np.nan

    trn = TypeRankNorm()
    trn.fit(df, df["STUDYTYPE"])
    out = trn.transform(df, df["STUDYTYPE"])

    assert pd.isna(out.loc[0, "age"])
    assert pd.isna(out.loc[5, "size"])
    # Other values still ranked
    assert not pd.isna(out.loc[1, "age"])


def test_type_rank_norm_binary_untouched():
    """Binary/indicator columns (<=3 unique values) are not rank-normalized."""
    df = _make_df()
    trn = TypeRankNorm()
    trn.fit(df, df["STUDYTYPE"])
    out = trn.transform(df, df["STUDYTYPE"])

    pd.testing.assert_series_equal(out["er_pos"], df["er_pos"])
    pd.testing.assert_series_equal(out["her2_pos"], df["her2_pos"])


def test_type_rank_norm_fit_transform_separate():
    """fit on train, transform on test — ranks learned from train only."""
    train = _make_df().iloc[:80]
    test = _make_df().iloc[80:]

    trn = TypeRankNorm()
    trn.fit(train, train["STUDYTYPE"])
    out = trn.transform(test, test["STUDYTYPE"])

    # Test ranks should be computed within test groups using test values only
    for st in (1, 2):
        mask = test["STUDYTYPE"] == st
        orig = test.loc[mask, "age"].values
        ranked = out.loc[mask, "age"].values
        order_orig = np.argsort(orig)
        order_rank = np.argsort(ranked)
        assert np.array_equal(order_orig, order_rank)


def test_type_rank_norm_small_group_fallback():
    """Groups with < 50 rows fall back to empirical CDF mapping (with warning)."""
    # Build data where STUDYTYPE 2 has only 5 rows (< 50)
    df = pd.DataFrame({
        "STUDYTYPE": [1] * 100 + [2] * 5,
        "age": list(range(100)) + [50, 51, 52, 53, 54],
        "size": list(range(100)) + [1.0, 2.0, 3.0, 4.0, 5.0],
    })

    trn = TypeRankNorm()
    trn.fit(df, df["STUDYTYPE"])

    # Transform on new data with a small group
    new = pd.DataFrame({
        "STUDYTYPE": [1, 1, 2, 2],
        "age": [10, 20, 50, 55],
        "size": [1.0, 2.0, 3.0, 6.0],
    })
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = trn.transform(new, new["STUDYTYPE"])
        # Should warn about small group
        assert any("fewer than 50" in str(warning.message).lower() for warning in w), (
            f"Expected warning about small group, got: {[str(x.message) for x in w]}"
        )

    # Type 2 values should be mapped through empirical CDF (type 2)
    # For age=50 in group 2: empirical CDF of training group 2 values [50,51,52,53,54]
    # rank of 50 = 1/5 = 0.2 (average ties, pct=True)
    st2_mask = new["STUDYTYPE"] == 2
    assert out.loc[st2_mask & (new["age"] == 50), "age"].iloc[0] == pytest.approx(0.2)
