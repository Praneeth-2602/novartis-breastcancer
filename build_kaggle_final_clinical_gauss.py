"""Build self-contained notebooks/kaggle_final_clinical_gauss.ipynb.

Final clinical-only (115 cols) ensemble:
  - Gaussian-rank averaging: norm.ppf((rank - 0.5) / n)
  - CoxRidge(l2=1.0)
  - XGBCox
  - ETMart
  - PairRisk (pairwise logistic ranking)
  - CatBoostMart (auto-enabled on Kaggle when catboost is installed)

Writes submission.csv with strict ['USUBJID', 'prediction'] validation.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "source": text.splitlines(keepends=True), "outputs": [], "execution_count": None}


def build():
    e2c = json.loads((ROOT / "notebooks" / "kaggle_e2c.ipynb").read_text())
    setup_src = "".join(e2c["cells"][2]["source"])
    feat_src = "".join(e2c["cells"][4]["source"])
    model_src = "".join(e2c["cells"][6]["source"])

    # Add scipy.stats.norm, threadpoolctl-free PairRisk, and optional CatBoost
    setup_src = setup_src.replace(
        "from scipy.optimize import minimize\n",
        "from scipy.optimize import minimize\nfrom scipy.special import expit\nfrom scipy.stats import norm\ntry:\n    from catboost import CatBoostRegressor\n    _HAS_CATBOOST = True\nexcept Exception:\n    _HAS_CATBOOST = False\n",
    )

    extra_models_src = '''
def gauss_rank(x):
    """Probit / Gaussian rank transform: norm.ppf((rank - 0.5) / n)."""
    r = pd.Series(np.asarray(x, dtype=float)).rank(method="average").to_numpy(dtype=float)
    n = max(len(r), 1)
    u = np.clip((r - 0.5) / n, 1e-6, 1.0 - 1e-6)
    return norm.ppf(u)


def _pr_prep_fit(X, clip=True):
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


def _pr_prep_apply(st, X):
    X = X.astype(float)
    Z = X.fillna(st["med"])
    if st["clip"]:
        Z = Z.clip(st["lo"], st["hi"], axis=1)
    Z = pd.concat([Z, X[st["miss"]].isna().astype(float).add_prefix("isna_")], axis=1)
    return ((Z - st["mu"]) / st["sd"]).fillna(0).values


class PairRisk:
    """Pairwise logistic ranking on comparable survival pairs."""

    def __init__(self, cols=None):
        self.cols = cols
        self.w = None
        self.st = None

    def fit(self, X, T, E):
        X = X[self.cols] if self.cols else X
        self.st = _pr_prep_fit(X)
        z = _pr_prep_apply(self.st, X)
        t = np.asarray(T, float)
        e = np.asarray(E, int)
        ok = (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
        i, j = np.where(ok & (e[:, None] == 1))

        def objective(w):
            s = z @ w
            d = s[j] - s[i]
            g = expit(d) / len(i)
            grad = np.bincount(j, g, len(t)) - np.bincount(i, g, len(t))
            return np.logaddexp(0, d).mean() + 0.75 * (w @ w), z.T @ grad + 1.5 * w

        self.w = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, X):
        X = X[self.cols] if self.cols else X
        return _pr_prep_apply(self.st, X) @ self.w


def _cb_martingale_target(T, E):
    """Martingale residual E - H0(T) under the Nelson-Aalen null model."""
    T = np.asarray(T, float)
    E = np.asarray(E, float)
    ut = np.unique(T)
    d = np.array([E[T == t].sum() for t in ut])
    nrisk = np.array([(T >= t).sum() for t in ut])
    H = np.cumsum(d / nrisk)
    return E - H[np.searchsorted(ut, T)]


class CatBoostMart:
    """CatBoost regression on Nelson-Aalen martingale residuals (active on Kaggle)."""

    def __init__(self, seed=42):
        self.seed = seed
        self.m = None
        self.st = None

    def fit(self, X, T, E):
        self.st = _pr_prep_fit(X)
        z = _pr_prep_apply(self.st, X)
        y = _cb_martingale_target(T, E)
        self.m = CatBoostRegressor(
            iterations=600,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=8.0,
            random_seed=self.seed,
            verbose=0,
        )
        self.m.fit(z, y)
        return self

    def predict(self, X):
        return self.m.predict(_pr_prep_apply(self.st, X))


class GaussianRankEnsemble:
    """Average members in Gaussian (probit) rank space."""

    def __init__(self, factories):
        self.factories = factories
        self.fitted = []

    def fit(self, X, T, E):
        self.fitted = []
        for name, fac in self.factories:
            m = fac().fit(X, T, E)
            self.fitted.append((name, m))
            print(f"  Fitted {name}")
        return self

    def predict(self, X):
        P = [gauss_rank(m.predict(X)) for _, m in self.fitted]
        return np.mean(P, axis=0)
'''.lstrip()

    run_src = '''
train = load_train()
tabs_train = load_all_longitudinal("train")
test = load_test()
tabs_test = load_all_longitudinal("test")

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

X_train = F_train[clin_cols].copy()
X_test = F_test.reindex(columns=clin_cols).copy()
print(f"Train: {X_train.shape}, Test: {X_test.shape}, CatBoost available: {_HAS_CATBOOST}")

factories = [
    ("CoxRidge(l2=1.0)", lambda: CoxRidge(l2=1.0)),
    ("XGBCox", lambda: XGBCox()),
    ("ETMart", lambda: ETMart()),
    ("PairRisk", lambda: PairRisk()),
]
if _HAS_CATBOOST:
    factories.append(("CatBoostMart", lambda: CatBoostMart(seed=42)))
else:
    print("  CatBoost not installed in this environment; running 4-member ensemble.")

ens = GaussianRankEnsemble(factories).fit(X_train, y_train, e_train)
test_pred = ens.predict(X_test)
'''.lstrip()

    sub_src = '''
# Per-STUDYTYPE ranking to (0, 1]
score = np.zeros(len(test_pred), dtype=float)
for st in sorted(F_test[STUDYTYPE_COL].unique()):
    mask = (F_test[STUDYTYPE_COL] == st).values
    score[mask] = rank01(test_pred[mask])

submission = pd.DataFrame({"USUBJID": test[ID_COL].astype(str).values, "prediction": score.astype(float)})

# Align to sample_submission.csv if present
sample_sub = None
for _p in (KAGGLE_INPUT / "sample_submission.csv", LOCAL_RAW / "sample_submission.csv"):
    if _p.exists():
        sample_sub = pd.read_csv(_p)
        break
if sample_sub is not None:
    assert list(sample_sub.columns) == ["USUBJID", "prediction"], f"Unexpected sample_submission cols: {list(sample_sub.columns)}"
    submission = sample_sub[["USUBJID"]].astype(str).merge(submission, on="USUBJID", how="left")
    assert len(submission) == len(sample_sub), f"Row mismatch: {len(submission)} vs {len(sample_sub)}"

assert list(submission.columns) == ["USUBJID", "prediction"], f"Bad columns: {list(submission.columns)}"
assert len(submission) == len(test), f"Row mismatch: {len(submission)} vs {len(test)}"
assert submission["USUBJID"].notna().all() and submission["USUBJID"].nunique() == len(submission), "Invalid/duplicate USUBJID"
assert submission["prediction"].notna().all() and np.isfinite(submission["prediction"].to_numpy(dtype=float)).all(), "NaN/Inf predictions"

submission["prediction"] = submission["prediction"].astype(float)
submission.to_csv("submission.csv", index=False)
print(f"Wrote submission.csv with {len(submission)} rows, columns={list(submission.columns)}")
print(submission.head(10))
elapsed = time.time() - start
print(f"Total runtime: {elapsed:.1f}s ({elapsed/60:.2f} min)")
'''.lstrip()

    nb = {
        "cells": [
            _md("# Final Clinical Gaussian-Rank Ensemble\n\nSelf-contained survival ranking pipeline on 115 clinical features (`CoxRidge(l2=1.0)`, `XGBCox`, `ETMart`, `PairRisk`, plus `CatBoostMart` auto-enabled on Kaggle), blended in Gaussian (probit) rank space with per-STUDYTYPE output ranking."),
            _md("## 1. Setup & helpers"),
            _code(setup_src),
            _md("## 2. Feature engineering"),
            _code(feat_src),
            _md("## 3. Models & Gaussian-rank ensemble"),
            _code(model_src),
            _code(extra_models_src),
            _md("## 4. Fit & predict"),
            _code(run_src),
            _md("## 5. Per-STUDYTYPE ranking & write submission.csv"),
            _code(sub_src),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = ROOT / "notebooks" / "kaggle_final_clinical_gauss.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {out}")


if __name__ == "__main__":
    build()
