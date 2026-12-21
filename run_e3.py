import os
os.environ["ADV_FILTER"] = "1"

import warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.model_selection import train_test_split

from src.evaluation.experiments import _load_data, _clinical_cols
from robust.adv_filter import run_adv_filter, run_adv_filter_sanity

X, y, event = _load_data()
clinical_cols = _clinical_cols(X.columns.tolist())
print(f"Loaded {X.shape[0]} rows, {X.shape[1]} features, {len(clinical_cols)} clinical cols")
print(f"STUDYTYPE values: {X['STUDYTYPE'].unique()}")

# All data is type 2, so split into train vs pseudo type-1 test
X_train, X_type1_test = train_test_split(X, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape[0]} rows, Pseudo type-1 test: {X_type1_test.shape[0]} rows")

log = run_adv_filter(X_train, X_type1_test, clinical_cols)
print(f"E3: auc_before={log['auc_before']}, auc_after={log['auc_after']}")
print(f"E3: dropped={log['dropped']}")
print(f"E3: kept={len(log['kept'])} cols")
print(f"E3: reason={log['reason']}")

# Sanity check: train vs type 2 (all data is type 2, so AUC should be near 0.5)
sanity_auc = run_adv_filter_sanity(X_train, X)
print(f"E3 sanity: train vs type 2 AUC={sanity_auc:.4f}")
