"""Generate notebooks/03_models/03_models.ipynb — self-contained (no src/ imports).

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
baseline_src = _read("src/features/baseline.py")
experiment_log_src = _read("src/evaluation/experiment_log.py")
harness_src = _read("src/evaluation/harness.py")
cox_src = _read("src/models/cox.py")
tabpfn_src = _read("src/models/tabpfn.py")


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
        "# --- src/features/baseline.py ---",
        _strip_imports(baseline_src),
        "# --- src/evaluation/experiment_log.py ---",
        _strip_imports(experiment_log_src),
        "# --- src/evaluation/harness.py ---",
        _strip_imports(harness_src),
        "# --- src/models/cox.py ---",
        _strip_imports(cox_src),
        "# --- src/models/tabpfn.py ---",
        _strip_imports(tabpfn_src),
    ]
)

nb = nbf.v4.new_notebook()
cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        "# Phase 3 — Models: Penalized Cox Core + TabPFN Member\n\n"
        "Two candidate members for the final blend:\n"
        "1. **Penalized Cox** (L1-penalized, `src/models/cox.py`) — sparse, interpretable baseline member.\n"
        "2. **TabPFN Survival** (`src/models/tabpfn.py`) — KM pseudo-observations + TabPFN classifier.\n\n"
        "Each is evaluated with paired 10x5-fold CV against the Phase 0 baseline (registry C ~0.5695 apparent).\n"
        "Acceptance: paired delta > 0.002, no loss on trial-like or stress scores.\n"
    )
)

cells.append(nbf.v4.new_markdown_cell("## Setup: inlined dependencies"))
cells.append(nbf.v4.new_code_cell(inlined_deps))

cells.append(
    nbf.v4.new_code_cell(
        "pd.set_option(\"display.width\", 200)\n"
        "pd.set_option(\"display.max_columns\", 50)\n\n"
        "FEATURES = [\"AGEGROUP\", \"ETHNIC\", \"MENOSTAT\", \"STAGEBSL\", \"META\", \"LOC\", \"HISTGRAD\"]"
    )
)

cells.append(nbf.v4.new_markdown_cell("## 1. Load data"))
cells.append(
    nbf.v4.new_code_cell(
        "train = load_train()\n"
        "print(\"train shape:\", train.shape)\n"
        "y = train[TARGET_TIME].to_numpy(dtype=float)\n"
        "e = train[TARGET_EVENT].to_numpy(dtype=float)\n"
        "print(\"Event rate:\", e.mean())"
    )
)

cells.append(nbf.v4.new_markdown_cell("## Clinical column list (E2 type-1 branch)"))
cells.append(
    nbf.v4.new_code_cell(
        "tabs = load_all_longitudinal(\"train\")\n"
        "F = build_features(train, tabs)\n"
        "keep = usable_columns(F)\n"
        "G = feature_groups(keep)\n"
        "CORE = [c for c in keep if c not in G[\"schedule\"] and c not in G[\"sparse\"]]\n"
        "clinical = [c for c in CORE if c.startswith(('p_','m_','r_','s_','e_','q_'))]\n"
        "print(f\"Clinical columns ({len(clinical)}):\")\n"
        "for c in clinical:\n"
        "    print(f\"  {c}\")"
    )
)

# ============ Penalized Cox ============
cells.append(
    nbf.v4.new_markdown_cell(
        "## 2. Penalized Cox (L1-penalized)\n\nL1-penalized Cox proportional hazards via lifelines. Alpha controls sparsity."
    )
)
cells.append(
    nbf.v4.new_code_cell(
        "pen_cox_factory = lambda: PenalizedCox(alpha=0.1)\n\n"
        "result_pen = run_experiment(\n"
        "    idea=\"Phase 3: penalized Cox (L1, alpha=0.1)\",\n"
        "    change=\"L1-penalized Cox on baseline features\",\n"
        "    X=train[FEATURES],\n"
        "    y=y,\n"
        "    event=e,\n"
        "    model_factory=pen_cox_factory,\n"
        "    baseline_registry_c=0.5695,\n"
        "    min_delta=0.002,\n"
        ")\n\n"
        "print(f\"Mean registry C: {result_pen.mean_registry_c:.4f} (SE {result_pen.se_registry_c:.4f})\")\n"
        "print(f\"Paired delta vs baseline: {result_pen.paired_delta_mean:.4f}\")\n"
        "print(f\"Wins out of folds: {result_pen.wins_out_of_folds}\")\n"
        "print(f\"Kept: {result_pen.kept}\")"
    )
)

# ============ Stability Selection Cox ============
cells.append(
    nbf.v4.new_markdown_cell(
        "## 3. Stability Selection Cox\n\nSubsamples data, fits PenalizedCox on each, keeps features selected above a frequency threshold. Robust feature selection per DREAM/MONALEESA approach."
    )
)
cells.append(
    nbf.v4.new_code_cell(
        "stab_cox_factory = lambda: StabilitySelectionCox(\n"
        "    alpha=0.1, n_subsamples=30, subsample_frac=0.7, threshold=0.6, random_state=42\n"
        ")\n\n"
        "result_stab = run_experiment(\n"
        "    idea=\"Phase 3: stability selection Cox\",\n"
        "    change=\"Stability selection wrapper around L1-penalized Cox\",\n"
        "    X=train[FEATURES],\n"
        "    y=y,\n"
        "    event=e,\n"
        "    model_factory=stab_cox_factory,\n"
        "    baseline_registry_c=0.5695,\n"
        "    min_delta=0.002,\n"
        ")\n\n"
        "print(f\"Mean registry C: {result_stab.mean_registry_c:.4f} (SE {result_stab.se_registry_c:.4f})\")\n"
        "print(f\"Paired delta vs baseline: {result_stab.paired_delta_mean:.4f}\")\n"
        "print(f\"Kept: {result_stab.kept}\")"
    )
)

# ============ TabPFN Survival ============
cells.append(
    nbf.v4.new_markdown_cell(
        "## 4. TabPFN Survival (KM pseudo-observations)\n\nTabPFN classifier trained on KM pseudo-observations at the day-99 horizon. Per plan Phase 3.\n\nRequires `tabpfn` package and internet access to download pre-trained model weights. Skipped if unavailable."
    )
)
cells.append(
    nbf.v4.new_code_cell(
        "result_tab = None\n"
        "try:\n"
        "    tabpfn_factory = lambda: TabPFNSurvival(\n"
        "        horizon=99.0, n_estimators=8, random_state=42, device=\"cpu\", max_features=len(FEATURES)\n"
        "    )\n\n"
        "    result_tab = run_experiment(\n"
        "        idea=\"Phase 3: TabPFN survival (KM pseudo-obs, horizon=99)\",\n"
        "        change=\"TabPFN over KM pseudo-observations on baseline features\",\n"
        "        X=train[FEATURES],\n"
        "        y=y,\n"
        "        event=e,\n"
        "        model_factory=tabpfn_factory,\n"
        "        baseline_registry_c=0.5695,\n"
        "        min_delta=0.002,\n"
        "    )\n\n"
        "    print(f\"Mean registry C: {result_tab.mean_registry_c:.4f} (SE {result_tab.se_registry_c:.4f})\")\n"
        "    print(f\"Paired delta vs baseline: {result_tab.paired_delta_mean:.4f}\")\n"
        "    print(f\"Wins out of folds: {result_tab.wins_out_of_folds}\")\n"
        "    print(f\"Kept: {result_tab.kept}\")\n"
        "except Exception as exc:\n"
        "    print(f\"TabPFN skipped ({type(exc).__name__}: {exc})\")\n"
        "    result_tab = None"
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        "## Summary\n\nAll three experiments are logged to `experiments/results.csv`. Members that pass the acceptance rule (paired delta > 0.002, no loss on trial-like/stress) advance to Phase 4 blending."
    )
)
cells.append(
    nbf.v4.new_code_cell(
        "results = read_results()\n"
        "print(\"Ideas:\", [r[\"idea\"] for r in results])\n"
        "print(\"Last few:\")\n"
        "for r in results[-3:]:\n"
        "    print(f\"  {r['idea']}: registry_c={r['registry_c']}, delta={r['paired_delta']}, kept={r['kept']}\")"
    )
)

nb["cells"] = cells
out_path = PROJECT_ROOT / "notebooks" / "03_models" / "03_models.ipynb"
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print(f"Phase 3 notebook written successfully -> {out_path}")
