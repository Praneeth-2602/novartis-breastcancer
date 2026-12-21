"""Compute baseline fold_c[repeat, fold] from frozen OOF predictions."""
import pandas as pd
import numpy as np

from src.data.load import (
    load_train, load_all_longitudinal, STUDYTYPE_COL, TARGET_TIME, TARGET_EVENT, ID_COL,
)
from src.features.baseline import build_features
from src.evaluation.harness import c_index


def main():
    train = load_train()
    tabs = load_all_longitudinal("train")
    F = build_features(train, tabs)
    st = train.set_index(ID_COL)[STUDYTYPE_COL].reindex(F.index)
    F[STUDYTYPE_COL] = st.values
    y = train.set_index(ID_COL)[TARGET_TIME].reindex(F.index).values
    event = train.set_index(ID_COL)[TARGET_EVENT].reindex(F.index).values

    oof = np.load("experiments/baseline/oof_rank_ensemble.npy")
    print(f"OOF shape: {oof.shape}")

    folds_df = pd.read_parquet("experiments/baseline/folds.parquet")
    usubj_to_row = {usubj: i for i, usubj in enumerate(F.index)}

    n_repeats = 10
    n_folds = 5
    fold_c = np.full((n_repeats, n_folds), np.nan)

    for repeat in range(n_repeats):
        for fold in range(n_folds):
            mask = (folds_df["repeat"] == repeat) & (folds_df["fold"] == fold)
            test_usubjs = folds_df.loc[mask, "USUBJID"].values
            rows = [usubj_to_row[u] for u in test_usubjs]
            oof_preds = oof[rows, repeat]
            y_test = y[rows]
            e_test = event[rows]
            fold_c[repeat, fold] = c_index(y_test, oof_preds, e_test)

    print("\nfold_c[repeat, fold]:")
    print(np.round(fold_c, 4))
    print()
    print("Mean C per repeat:")
    for r in range(n_repeats):
        print(f"  repeat {r}: {np.nanmean(fold_c[r]):.4f}")
    print()
    overall_mean = float(np.nanmean(fold_c))
    overall_se = float(np.nanstd(fold_c, ddof=1) / np.sqrt(np.sum(~np.isnan(fold_c))))
    print(f"Overall mean C (baseline registry_c): {overall_mean:.6f}")
    print(f"Overall SE (paired_delta_se): {overall_se:.6f}")
    print(f"Number of fold C values: {int(np.sum(~np.isnan(fold_c)))}")

    # Also compute baseline trial-like and stress C for reference
    # (These require the model, not just OOF - we'll compute them separately)
    return fold_c, overall_mean, overall_se


if __name__ == "__main__":
    main()
