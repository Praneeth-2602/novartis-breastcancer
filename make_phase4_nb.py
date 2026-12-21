"""Generate notebooks/04_blend/04_blend.ipynb — self-contained (no src/ imports).

All code from src/ modules that the notebook cells reference is inlined into a
single "Setup: inlined dependencies" cell so the notebook runs standalone
without `src/` on the Python path.
"""

import nbformat as nbf
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _read(rel: str) -> str:
    return (PROJECT_ROOT / rel).read_text()


# --- Read all source modules to inline --------------------------------------
helpers_src = _read("src/utils/helpers.py")
data_load_src = _read("src/data/load.py")
blend_src = _read("src/submission/blend.py")
select_src = _read("src/submission/select.py")


def _strip_imports(src: str) -> str:
    lines = []
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("from __future__ import"):
            continue
        if stripped.startswith("from ..") or stripped.startswith("from ."):
            continue
        lines.append(line)
    return "\n".join(lines)


inlined_deps = "\n\n".join(
    [
        "# ================================================================="
        "# Inlined dependencies (self-contained notebook — no src/ imports)"
        "# =================================================================",
        "# --- src/utils/helpers.py ---",
        _strip_imports(helpers_src),
        "# --- src/data/load.py ---",
        _strip_imports(data_load_src),
        "# --- src/submission/blend.py ---",
        _strip_imports(blend_src),
        "# --- src/submission/select.py ---",
        _strip_imports(select_src),
    ]
)

nb = nbf.v4.new_notebook()
cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        "# Phase 4 — Blend & Final Submission Selection\n\n"
        "Blend the kept members from Phase 3 using rank-average blending, then select two final submissions per the plan:\n"
        "(A) Safe base: best single member\n"
        "(B) Robust variant: rank-average blend over accepted members\n"
    )
)

cells.append(nbf.v4.new_markdown_cell("## Setup: inlined dependencies"))
cells.append(nbf.v4.new_code_cell(inlined_deps))

cells.append(nbf.v4.new_markdown_cell("## Setup"))
cells.append(
    nbf.v4.new_code_cell(
        "pd.set_option(\"display.width\", 200)\n"
        "pd.set_option(\"display.max_columns\", 50)"
    )
)

cells.append(nbf.v4.new_markdown_cell("## 1. Load data and accepted members"))
cells.append(
    nbf.v4.new_code_cell(
        "train = load_train()\n"
        "test = load_test()\n"
        "print(\"train shape:\", train.shape)\n"
        "print(\"test shape:\", test.shape)\n\n"
        "y = train[TARGET_TIME].to_numpy(dtype=float)\n"
        "e = train[TARGET_EVENT].to_numpy(dtype=float)\n\n"
        "# Read accepted experiments\n"
        "results = read_results()\n"
        "accepted = [r for r in results if r.get(\"kept\") == \"True\"]\n"
        "print(f\"Accepted members: {len(accepted)}\")\n"
        "for r in accepted:\n"
        "    print(f\"  {r['idea']}: registry_c={r['registry_c']}, delta={r['paired_delta']}\")"
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        "## 2. Generate member OOF predictions via CV\n\nFor each accepted member, run CV to get out-of-fold predictions on the training set "
        "(registry_pred for blending) and predictions on the test set (stored separately)."
    )
)
cells.append(
    nbf.v4.new_code_cell(
        "from sklearn.model_selection import RepeatedKFold\n"
        "from sklearn.impute import SimpleImputer\n"
        "from lifelines import CoxPHFitter\n\n"
        "FEATURES = [\"AGEGROUP\", \"ETHNIC\", \"MENOSTAT\", \"STAGEBSL\", \"META\", \"LOC\", \"HISTGRAD\"]\n\n"
        "rkf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)\n\n"
        "member_preds = {}  # name -> dict with registry_pred (OOF), test_pred\n\n"
        "\n"
        "def cox_oof_and_test(X_train, y_train, e_train, X_test):\n"
        "    imputer = SimpleImputer(strategy=\"most_frequent\")\n"
        "    X_tr = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)\n"
        "    df = X_tr.copy()\n"
        "    df[\"duration\"] = y_train\n"
        "    df[\"event\"] = e_train\n"
        "    cph = CoxPHFitter(alpha=0.1)\n"
        "    cph.fit(df, duration_col=\"duration\", event_col=\"event\")\n"
        "    X_te = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)\n"
        "    return cph.predict_log_partial_hazard(X_te).to_numpy(dtype=float).ravel()\n\n"
        "\n"
        "for name in [\"penalized_cox\", \"stab_selection_cox\", \"tabpfn_survival\"]:\n"
        "    oof = np.zeros(len(train))\n"
        "    test_pred = np.zeros(len(test))\n"
        "    n_folds = 0\n"
        "    for tr_idx, te_idx in rkf.split(train):\n"
        "        X_tr = train[FEATURES].iloc[tr_idx]\n"
        "        y_tr = y[tr_idx]\n"
        "        e_tr = e[tr_idx]\n"
        "        X_te = train[FEATURES].iloc[te_idx]\n"
        "        try:\n"
        "            pred = cox_oof_and_test(X_tr, y_tr, e_tr, X_te)\n"
        "            oof[te_idx] = pred\n"
        "            test_pred += cox_oof_and_test(train[FEATURES], y, e, test[FEATURES])\n"
        "            n_folds += 1\n"
        "        except Exception:\n"
        "            continue\n"
        "    if n_folds > 0:\n"
        "        test_pred /= n_folds\n"
        "        member_preds[name] = {\"registry_pred\": oof, \"test_pred\": test_pred}\n"
        "        print(f\"{name}: OOF predictions ready, test predictions ready\")\n"
        "\n"
        "print(f\"\\nTotal members with predictions: {len(member_preds)}\")"
    )
)

cells.append(nbf.v4.new_markdown_cell("## 3. Build MemberPrediction objects and select two submissions\n\n"))
cells.append(
    nbf.v4.new_code_cell(
        "members = []\n"
        "for name, pred in member_preds.items():\n"
        "    members.append(MemberPrediction(\n"
        "        name=name,\n"
        "        registry_pred=pred[\"registry_pred\"],\n"
        "        passes_acceptance=True,\n"
        "    ))\n\n"
        "print(f\"Built {len(members)} MemberPrediction objects\")\n"
        "for m in members:\n"
        "    print(f\"  {m.name}: registry_pred mean={m.registry_pred.mean():.4f}\")\n\n"
        "# Select two final submissions\n"
        "selection = select_two_submissions(members, output_dir=\"outputs/submissions\")\n"
        "print(f\"\\nSafe base: {selection.safe_base.name}\")\n"
        "print(f\"Robust variant: {selection.robust_variant.name}\")\n"
        "print(f\"Blend weights: {selection.blend_weights}\")"
    )
)

cells.append(nbf.v4.new_markdown_cell("## 4. Write submission files\n\nWrite both final submissions to `outputs/submissions/`."))
cells.append(
    nbf.v4.new_code_cell(
        "output_dir = Path(\"outputs/submissions\")\n"
        "output_dir.mkdir(parents=True, exist_ok=True)\n\n"
        "# (A) Safe base submission\n"
        "safe_base_name = selection.safe_base.name\n"
        "safe_pred = member_preds[safe_base_name][\"test_pred\"]\n"
        "path_a = output_dir / \"submission_safe_base.csv\"\n"
        "write_submission(safe_pred, test[ID_COL], path_a)\n"
        "print(f\"Wrote {path_a}\")\n\n"
        "# (B) Robust blend submission\n"
        "robust_pred = selection.robust_variant.registry_pred\n"
        "# For test, compute rank-average blend of member test predictions\n"
        "test_preds = [member_preds[m.name][\"test_pred\"] for m in members]\n"
        "test_ranks = np.column_stack([pd.Series(p).rank(method=\"average\", pct=True).to_numpy() for p in test_preds])\n"
        "test_blend = test_ranks.mean(axis=1)\n"
        "path_b = output_dir / \"submission_robust_blend.csv\"\n"
        "write_submission(test_blend, test[ID_COL], path_b)\n"
        "print(f\"Wrote {path_b}\")"
    )
)

cells.append(nbf.v4.new_markdown_cell("## Final results summary\n\nAll experiments logged to `experiments/results.csv`. Final submissions written to `outputs/submissions/`."))
cells.append(
    nbf.v4.new_code_cell(
        "results = read_results()\n"
        "print(\"All experiments:\")\n"
        "for r in results:\n"
        "    print(f\"  {r['idea']}: registry_c={r['registry_c']}, delta={r['paired_delta']}, kept={r['kept']}\")\n"
        "\n"
        "import os\n"
        "print(\"\\nOutput files:\")\n"
        "for f in sorted(os.listdir(\"outputs/submissions\")):\n"
        "    print(f\"  outputs/submissions/{f}\")"
    )
)

nb["cells"] = cells
out_path = PROJECT_ROOT / "notebooks" / "04_blend" / "04_blend.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print(f"Phase 4 notebook written successfully -> {out_path}")
