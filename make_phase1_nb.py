import nbformat as nbf
import sys
sys.path.insert(0, "/Users/praneethpalugula/P-drive/Projects/ml/novartis-breastcancer")

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
    "# Phase 1 — Feature Engineering: Per-STUDYTYPE Rank Normalization + STUDYTYPE Routing\n\n"
    "Goal: apply per-STUDYTYPE rank normalization to baseline features and confirm the pipeline wires up for STUDYTYPE routing (registry vs trial). "
    "All labeled training rows are STUDYTYPE 2 (registry), so rank-normalization within type is a no-op on train here but is the correct transform to apply at test time when STUDYTYPE 1 (trial) rows appear.\n\n"
    "Per the plan:\n"
    "- per-STUDYTYPE rank normalization removes cross-type shifts at no cost to the score\n"
    "- STUDYTYPE routing: route predictions by type (registry baseline, trial shrinkage prior)\n"
    "- fit the transform inside each fold to avoid leakage"
))

cells.append(nbf.v4.new_markdown_cell("## Setup"))
cells.append(nbf.v4.new_code_cell(
    "from pathlib import Path\n"
    "import numpy as np\n"
    "import pandas as pd\n\n"
    "from src.data import load\n"
    "from src.features import engineer\n"
    "from src.evaluation import harness, experiment_log\n"
    "from src.models import cox\n\n"
    "pd.set_option(\"display.width\", 200)\n"
    "pd.set_option(\"display.max_columns\", 50)\n\n"
    "FEATURES = [\"AGEGROUP\", \"ETHNIC\", \"MENOSTAT\", \"STAGEBSL\", \"META\", \"LOC\", \"HISTGRAD\"]"
))

cells.append(nbf.v4.new_markdown_cell("## 1. Load data"))
cells.append(nbf.v4.new_code_cell(
    "train = load.load_train()\n"
    "print(\"train shape:\", train.shape)\n"
    "print(\"STUDYTYPE value counts:\")\n"
    "print(train[load.STUDYTYPE_COL].value_counts(dropna=False))\n"
    "print()\n"
    "print(\"Event (PROGRESS) rate:\", train[load.TARGET_EVENT].mean())"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 2. Per-STUDYTYPE rank normalization\n\n"
    "Rank-normalize continuous baseline features within each STUDYTYPE. On train (STUDYTYPE 2 only) this reduces to "
    "rank-normalization within registry — still a useful monotonic transform that makes Cox coefficients robust to scale.\n\n"
    "Called fold-by-fold inside CV (fit on train, apply to test) to avoid leakage. Here we demonstrate on the full frame for inspection."
))
cells.append(nbf.v4.new_code_cell(
    "X = train[FEATURES].copy()\n"
    "st = train[load.STUDYTYPE_COL]\n\n"
    "X_rank = engineer.per_studytype_rank_normalize(X, st)\n\n"
    "display(X_rank.head())\n"
    "print()\n"
    "print(\"Rank-normalized feature ranges (per STUDYTYPE):\")\n"
    "for st_val in sorted(train[load.STUDYTYPE_COL].unique()):\n"
    "    mask = st == st_val\n"
    "    print(f\"  STUDYTYPE {st_val}: n={mask.sum()}\")\n"
    "    for col in FEATURES:\n"
    "        vals = X_rank.loc[mask, col]\n"
    "        print(f\"    {col}: min={vals.min():.4f}, max={vals.max():.4f}\")"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 3. Baseline vs rank-normalized Cox (apparent C-index)\n\n"
    "Compare a Cox model on raw features vs rank-normalized features. This is an apparent (train) check; "
    "proper paired CV comes in the experiment below.\n\n"
    "STUDYTYPE is dropped before fitting Cox (it is used only for grouping the rank transform)."
))
cells.append(nbf.v4.new_code_cell(
    "from sklearn.impute import SimpleImputer\n"
    "from lifelines import CoxPHFitter\n\n"
    "y = train[load.TARGET_TIME].to_numpy(dtype=float)\n"
    "e = train[load.TARGET_EVENT].to_numpy(dtype=float)\n\n"
    "def cox_apparent_c(X_df):\n"
    "    X_df = X_df.drop(columns=[load.STUDYTYPE_COL], errors=\"ignore\")\n"
    "    imputer = SimpleImputer(strategy=\"most_frequent\")\n"
    "    X_imp = pd.DataFrame(imputer.fit_transform(X_df), columns=X_df.columns, index=X_df.index)\n"
    "    df = X_imp.copy()\n"
    "    df[\"duration\"] = y\n"
    "    df[\"event\"] = e\n"
    "    cph = CoxPHFitter(alpha=0.1)\n"
    "    cph.fit(df, duration_col=\"duration\", event_col=\"event\")\n"
    "    pred = cph.predict_log_partial_hazard(X_imp).to_numpy(dtype=float).ravel()\n"
    "    return harness.c_index(y, pred, e)\n\n"
    "c_raw = cox_apparent_c(X)\n"
    "c_rank = cox_apparent_c(X_rank)\n"
    "print(f\"Apparent C-index, raw features:   {c_raw:.4f}\")\n"
    "print(f\"Apparent C-index, rank-norm feats: {c_rank:.4f}\")"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 4. Paired 10x5-fold CV experiment: rank-normalized Cox\n\n"
    "Run a proper paired CV experiment comparing rank-normalized Cox against the Phase 0 baseline. "
    "This logs to experiments/results.csv.\n\n"
    "The baseline registry C to beat is 0.5695 (apparent train). Paired delta > 0.002 and no loss on "
    "trial-like/stress scores are required to keep the change."
))
cells.append(nbf.v4.new_code_cell(
    "class RankNormCox:\n"
    "    \"\"\"Cox model with per-STUDYTYPE rank normalization fit inside each fold.\"\"\"\n"
    "\n"
    "    def __init__(self, alpha: float = 0.1):\n"
    "        self.alpha = alpha\n"
    "        self.feature_names_in_: list[str] = []\n"
    "        self.cph_ = None\n"
    "\n"
    "    def fit(self, X: pd.DataFrame, y, event=None, **kwargs):\n"
    "        X = X.drop(columns=[load.STUDYTYPE_COL], errors=\"ignore\")\n"
    "        self.feature_names_in_ = list(X.columns)\n"
    "        st = X[load.STUDYTYPE_COL] if load.STUDYTYPE_COL in X.columns else None\n"
    "        X_rn = engineer.per_studytype_rank_normalize(X, st)\n"
    "        X_rn = X_rn.drop(columns=[load.STUDYTYPE_COL], errors=\"ignore\")\n"
    "        imputer = SimpleImputer(strategy=\"most_frequent\")\n"
    "        X_imp = pd.DataFrame(imputer.fit_transform(X_rn), columns=X_rn.columns, index=X_rn.index)\n"
    "        df = X_imp.copy()\n"
    "        df[\"duration\"] = np.asarray(y, dtype=float)\n"
    "        df[\"event\"] = np.asarray(event, dtype=float)\n"
    "        self.cph_ = CoxPHFitter(alpha=self.alpha)\n"
    "        self.cph_.fit(df, duration_col=\"duration\", event_col=\"event\")\n"
    "        self._imputer = imputer\n"
    "        return self\n"
    "\n"
    "    def predict(self, X: pd.DataFrame) -> np.ndarray:\n"
    "        X = X.drop(columns=[load.STUDYTYPE_COL], errors=\"ignore\")\n"
    "        X = X[self.feature_names_in_]\n"
    "        st = X[load.STUDYTYPE_COL] if load.STUDYTYPE_COL in X.columns else None\n"
    "        X_rn = engineer.per_studytype_rank_normalize(X, st)\n"
    "        X_rn = X_rn.drop(columns=[load.STUDYTYPE_COL], errors=\"ignore\")\n"
    "        X_imp = pd.DataFrame(self._imputer.transform(X_rn), columns=X_rn.columns, index=X_rn.index)\n"
    "        X_imp = X_imp[self.feature_names_in_]\n"
    "        return self.cph_.predict_log_partial_hazard(X_imp).to_numpy(dtype=float).ravel()\n\n"
    "model_factory = lambda: RankNormCox(alpha=0.1)\n\n"
    "result = harness.run_experiment(\n"
    "    idea=\"Phase 1: per-STUDYTYPE rank-normalized Cox\",\n"
    "    change=\"Cox on rank-normalized baseline features (fit rank norm inside fold)\",\n"
    "    X=train[FEATURES + [load.STUDYTYPE_COL]],\n"
    "    y=y,\n"
    "    event=e,\n"
    "    model_factory=model_factory,\n"
    "    baseline_registry_c=0.5695,\n"
    "    min_delta=0.002,\n"
    ")\n\n"
    "print(f\"Mean registry C: {result.mean_registry_c:.4f} (SE {result.se_registry_c:.4f})\")\n"
    "print(f\"Paired delta vs baseline: {result.paired_delta_mean:.4f}\")\n"
    "print(f\"Wins out of folds: {result.wins_out_of_folds}\")\n"
    "print(f\"Kept: {result.kept}\")"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 5. STUDYTYPE routing (concept)\n\n"
    "At test time, STUDYTYPE 1 (trial) rows will appear with no labels. The routing idea:\n"
    "- STUDYTYPE 2 (registry): use the rank-normalized Cox model directly\n"
    "- STUDYTYPE 1 (trial): blend the Cox prediction with the clinical risk score as a shrinkage prior "
    "(see `clinical_risk_score` in `src/features/engineer.py`)\n\n"
    "This is a no-op on train (no STUDYTYPE 1 rows) but defines the inference path."
))
cells.append(nbf.v4.new_code_cell(
    "from src.features import engineer\n\n"
    "# Demonstrate clinical risk score on registry features\n"
    "risk = engineer.clinical_risk_score(train)\n"
    "print(\"Clinical risk score (first 5):\")\n"
    "print(risk.head())\n"
    "print()\n"
    "print(f\"Risk score mean: {risk.mean():.4f}, std: {risk.std():.4f}\")\n"
    "print()\n"
    "print(\"Routing rule (inference):\")\n"
    "print(\"  STUDYTYPE 2 (registry): Cox prediction only\")\n"
    "print(\"  STUDYTYPE 1 (trial):   blend Cox + clinical risk score as shrinkage prior\")"
))

cells.append(nbf.v4.new_markdown_cell(
    "## Next steps\n\n"
    "- If rank normalization keeps or improves the paired delta, move to Phase 3 "
    "(`notebooks/03_models/`) for the TabPFN member and penalized Cox core.\n"
    "- The STUDYTYPE routing path is exercised at inference time when trial rows appear in the test set.\n"
    "- Phase 4 (`notebooks/04_blend/`) will blend members and select two submissions."
))

nb["cells"] = cells
nbf.write(nb, "notebooks/02_features/02_features.ipynb")
print("Phase 1 notebook written successfully")
