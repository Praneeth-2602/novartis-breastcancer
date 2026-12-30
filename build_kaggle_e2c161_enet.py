"""Generate self-contained notebooks/kaggle_e2c161_enet.ipynb and add
Phase 2 per-STUDYTYPE missing-rate diagnostics + DROP_PHASE2_FOR_TYPE1 switch
to all kaggle_*.ipynb notebooks.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.features import phase2 as p2_mod


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "source": text.splitlines(keepends=True), "outputs": [], "execution_count": None}


PHASE2_CODE = inspect.getsource(p2_mod)

PHASE2_DIAG_CODE = '''
# ===== Phase 2 diagnostics & Type-1 switch =====
DROP_PHASE2_FOR_TYPE1 = False  # Set True to drop Phase 2 columns for STUDYTYPE == 1 rows

def _build_p2_frame(base_df, tabs_dict, F_base_df):
    fams = build_all_phase2_families(base_df, tabs_dict, F_base_df)
    return pd.concat([df.reindex(F_base_df.index) for df in fams.values()], axis=1)

P2_train = _build_p2_frame(train, tabs_train, F_train)
P2_test = _build_p2_frame(test, tabs_test, F_test)
p2_usable_cols = [c for c in usable_columns(P2_train) if c not in F_train.columns]
print(f"Phase 2 usable columns: {len(p2_usable_cols)} (DROP_PHASE2_FOR_TYPE1={DROP_PHASE2_FOR_TYPE1})")

# Print per-STUDYTYPE missing rate for every Phase 2 column on test (and train for reference)
print("\\nPer-STUDYTYPE missing rate for Phase 2 columns (test set vs train set):")
print(f"  {'column':28s} {'train_ST2':>10s} " + " ".join(f"{'test_ST'+str(st):>10s}" for st in sorted(test[STUDYTYPE_COL].dropna().unique())))
st_test = test.set_index(ID_COL)[STUDYTYPE_COL].reindex(P2_test.index)
for c in p2_usable_cols:
    tr_miss = float(P2_train[c].isna().mean()) if c in P2_train.columns else 1.0
    parts = []
    for st in sorted(st_test.dropna().unique()):
        m = st_test == st
        te_miss = float(P2_test.loc[m, c].isna().mean()) if (c in P2_test.columns and m.any()) else 1.0
        parts.append(f"{te_miss:9.1%}")
    print(f"  {c:28s} {tr_miss:9.1%} " + " ".join(f"{p:>10s}" for p in parts))
'''.lstrip()


def build_e2c161_enet():
    base_nb = json.loads((ROOT / "notebooks" / "kaggle_e2c.ipynb").read_text())
    # Grab setup, feature engineering, and model helpers directly from kaggle_e2c.ipynb
    setup_src = "".join(base_nb["cells"][2]["source"])
    feat_src = "".join(base_nb["cells"][4]["source"])
    model_src = "".join(base_nb["cells"][6]["source"])

    # Add lifelines import (optional safe fallback) to setup
    setup_src = setup_src.replace(
        "import xgboost as xgb\n",
        "import xgboost as xgb\ntry:\n    from lifelines import CoxPHFitter\n    _HAS_LIFELINES = True\nexcept Exception:\n    _HAS_LIFELINES = False\n",
    )

    enet_src = '''
def _enet_prep_fit(X, clip=True):
    X = X.astype(float)
    med = X.median()
    miss = [c for c in X.columns if X[c].isna().mean() > 0.05]
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    Z = X.fillna(med)
    if clip:
        Z = Z.clip(lo, hi, axis=1)
    Z = pd.concat([Z, X[miss].isna().astype(float).add_prefix("isna_")], axis=1)
    mu, sd = Z.mean(), Z.std().replace(0, 1)
    return {"med": med, "miss": miss, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "clip": clip}


def _enet_prep_apply(st, X):
    X = X.astype(float)
    Z = X.fillna(st["med"])
    if st["clip"]:
        Z = Z.clip(st["lo"], st["hi"], axis=1)
    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


class ElasticNetCox:
    """L1/L2-penalized CoxPH via lifelines (falls back to CoxRidge if unavailable/non-convergent)."""

    def __init__(self, penalizer=0.2, l1_ratio=0.5, cols=None):
        self.penalizer = penalizer
        self.l1_ratio = l1_ratio
        self.cols = cols
        self.cph = None
        self.fallback = None
        self.st = None
        self.keep_idx = None

    def fit(self, X, T, E):
        X = X[self.cols] if self.cols else X
        self.st = _enet_prep_fit(X)
        Z = _enet_prep_apply(self.st, X)
        sd = Z.std(axis=0)
        self.keep_idx = np.where(sd > 1e-8)[0]
        if (not _HAS_LIFELINES) or len(self.keep_idx) == 0:
            self.fallback = CoxRidge(l2=max(self.penalizer, 0.5)).fit(X, T, E)
            return self
        Z_k = Z[:, self.keep_idx]
        df = pd.DataFrame(Z_k, columns=[f"f{i}" for i in range(Z_k.shape[1])])
        df["T"] = np.asarray(T, float)
        df["E"] = np.asarray(E, float)
        try:
            cph = CoxPHFitter(penalizer=self.penalizer, l1_ratio=self.l1_ratio)
            cph.fit(df, duration_col="T", event_col="E", show_progress=False)
            self.cph = cph
            nz = int(np.sum(np.abs(cph.params_.to_numpy(dtype=float)) > 1e-4))
            print(f"ElasticNetCox converged: {nz}/{len(self.keep_idx)} nonzero coefs")
        except Exception as exc:
            print(f"ElasticNetCox failed ({exc}); falling back to CoxRidge")
            self.fallback = CoxRidge(l2=max(self.penalizer, 0.5)).fit(X, T, E)
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        if self.fallback is not None:
            return self.fallback.predict(X)
        Z = _enet_prep_apply(self.st, X)[:, self.keep_idx]
        df = pd.DataFrame(Z, columns=[f"f{i}" for i in range(Z.shape[1])])
        return self.cph.predict_log_partial_hazard(df).to_numpy(dtype=float).ravel()
'''.lstrip()

    load_src = '''
train = load_train()
tabs_train = load_all_longitudinal("train")
test = load_test()
tabs_test = load_all_longitudinal("test")

# Assert STUDYTYPE integrity
assert test[STUDYTYPE_COL].notna().all(), "test STUDYTYPE contains nulls"
assert set(test[STUDYTYPE_COL].unique()).issubset({1, 2}), f"Unexpected STUDYTYPE: {test[STUDYTYPE_COL].unique()}"

F_train = build_features(train, tabs_train)
F_test = build_features(test, tabs_test)
F_train[STUDYTYPE_COL] = train.set_index(ID_COL)[STUDYTYPE_COL].reindex(F_train.index).values
F_test[STUDYTYPE_COL] = test.set_index(ID_COL)[STUDYTYPE_COL].reindex(F_test.index).values

y_train = train.set_index(ID_COL)[TARGET_TIME].reindex(F_train.index).values.astype(float)
e_train = train.set_index(ID_COL)[TARGET_EVENT].reindex(F_train.index).values.astype(float)

keep = usable_columns(F_train.drop(columns=[STUDYTYPE_COL]))
G = feature_groups(keep)
CORE = [c for c in keep if c not in G["schedule"] and c not in G["sparse"]]
clin_cols = [c for c in CORE if c.startswith(("p_", "m_", "r_", "s_", "e_", "q_"))]
print(f"Train: {F_train.shape}, Test: {F_test.shape}, E2c clinical cols: {len(clin_cols)}")
'''.lstrip()

    fit_src = '''
def make_4member_ensemble():
    return RankEnsemble([
        lambda: CoxRidge(l2=0.05),
        lambda: XGBCox(),
        lambda: ETMart(),
        lambda: ElasticNetCox(penalizer=0.2, l1_ratio=0.5),
    ])

# Align Phase 2 columns on train/test
X_train_115 = F_train[clin_cols].copy()
X_test_115 = F_test.reindex(columns=clin_cols).copy()

X_train_161 = pd.concat([X_train_115, P2_train.reindex(columns=p2_usable_cols)], axis=1)
X_test_161 = pd.concat([X_test_115, P2_test.reindex(columns=p2_usable_cols)], axis=1)

print(f"Fitting 4-member E2c_161+ENetCox on {X_train_161.shape[1]} columns...")
ens_161 = make_4member_ensemble().fit(X_train_161, y_train, e_train)
test_pred = ens_161.predict(X_test_161)

if DROP_PHASE2_FOR_TYPE1:
    st1_mask = (F_test[STUDYTYPE_COL] == 1).values
    if st1_mask.any():
        print(f"DROP_PHASE2_FOR_TYPE1=True: fitting 115-col E2c+ENetCox for {int(st1_mask.sum())} STUDYTYPE==1 rows...")
        ens_115 = make_4member_ensemble().fit(X_train_115, y_train, e_train)
        test_pred[st1_mask] = ens_115.predict(X_test_115.iloc[st1_mask])
    else:
        print("DROP_PHASE2_FOR_TYPE1=True, but no STUDYTYPE==1 rows present in test.")
'''.lstrip()

    sub_src = '''
# Rank predictions within each STUDYTYPE group
score = np.zeros(len(test_pred), dtype=float)
for st in sorted(F_test[STUDYTYPE_COL].unique()):
    mask = (F_test[STUDYTYPE_COL] == st).values
    score[mask] = rank01(test_pred[mask])

submission = pd.DataFrame({"USUBJID": test[ID_COL].astype(str).values, "prediction": score.astype(float)})

# Align to sample_submission.csv if available
sample_sub = None
for _p in (KAGGLE_INPUT / "sample_submission.csv", LOCAL_RAW / "sample_submission.csv"):
    if _p.exists():
        sample_sub = pd.read_csv(_p)
        break
if sample_sub is not None:
    expected_cols = list(sample_sub.columns)
    assert expected_cols == ["USUBJID", "prediction"], f"Unexpected sample_submission columns: {expected_cols}"
    submission = sample_sub[["USUBJID"]].astype(str).merge(submission, on="USUBJID", how="left")
    assert len(submission) == len(sample_sub), f"Row count mismatch: {len(submission)} vs {len(sample_sub)}"

# Strict format & integrity checks
assert list(submission.columns) == ["USUBJID", "prediction"], f"Bad columns: {list(submission.columns)}"
assert len(submission) == len(test), f"Row count mismatch: {len(submission)} vs {len(test)}"
assert submission["USUBJID"].notna().all() and submission["USUBJID"].nunique() == len(submission), "Invalid or duplicate USUBJID"
assert submission["prediction"].notna().all(), "submission contains NaN predictions"
assert np.isfinite(submission["prediction"].to_numpy(dtype=float)).all(), "submission contains non-finite predictions"

submission["prediction"] = submission["prediction"].astype(float)
submission.to_csv("submission.csv", index=False)
print(f"Wrote submission.csv with {len(submission)} rows, columns={list(submission.columns)}")
print(submission.head(10))
elapsed = time.time() - start
print(f"Total runtime: {elapsed:.1f}s ({elapsed/60:.2f} min)")
'''.lstrip()

    nb = {
        "cells": [
            _md("# Kaggle E2c_161 + ElasticNetCox Submission — Novartis Breast Cancer\n\nSelf-contained 4-member rank ensemble (`CoxRidge(l2=0.05)`, `XGBCox`, `ETMart`, `ElasticNetCox(penalizer=0.2, l1_ratio=0.5)`) on 115 clinical + 46 Phase 2 features (161 cols). Includes per-STUDYTYPE Phase 2 missing-rate diagnostics, `DROP_PHASE2_FOR_TYPE1` switch, and per-STUDYTYPE `rank01` output."),
            _md("## 1. Setup & helpers (self-contained)"),
            _code(setup_src),
            _md("## 2. Baseline & Phase 2 feature engineering"),
            _code(feat_src),
            _code(PHASE2_CODE),
            _md("## 3. Models (including ElasticNetCox)"),
            _code(model_src),
            _code(enet_src),
            _md("## 4. Load data & build features"),
            _code(load_src),
            _md("## 5. Phase 2 per-STUDYTYPE missing rates & Type-1 switch"),
            _code(PHASE2_DIAG_CODE),
            _md("## 6. Fit 4-member ensemble & predict"),
            _code(fit_src),
            _md("## 7. Per-STUDYTYPE ranking & write submission.csv"),
            _code(sub_src),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out_path = ROOT / "notebooks" / "kaggle_e2c161_enet.ipynb"
    out_path.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {out_path}")


def patch_existing_kaggle_nbs():
    diag_block = '''
# ===== Phase 2 per-STUDYTYPE missing-rate diagnostics & Type-1 switch =====
DROP_PHASE2_FOR_TYPE1 = False  # Switch to drop Phase 2 columns for STUDYTYPE == 1 rows
'''.lstrip() + PHASE2_CODE + "\n" + PHASE2_DIAG_CODE
    for fname in ["kaggle_baseline.ipynb", "kaggle_e2c.ipynb", "kaggle_e2d.ipynb"]:
        p = ROOT / "notebooks" / fname
        nb = json.loads(p.read_text())
        already = any("DROP_PHASE2_FOR_TYPE1" in "".join(c.get("source", [])) for c in nb["cells"])
        if already:
            print(f"{fname}: already patched")
            continue
        # Insert before last markdown ("## Runtime")
        insert_idx = max(len(nb["cells"]) - 2, 1)
        nb["cells"].insert(insert_idx, _md("## Phase 2 per-STUDYTYPE missing-rate diagnostics & switch"))
        nb["cells"].insert(insert_idx + 1, _code(diag_block))
        p.write_text(json.dumps(nb, indent=1))
        print(f"Patched {fname}")


if __name__ == "__main__":
    build_e2c161_enet()
    patch_existing_kaggle_nbs()
