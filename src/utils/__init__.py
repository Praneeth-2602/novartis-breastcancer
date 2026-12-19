"""Utility helpers."""

from __future__ import annotations

from pathlib import Path

from .helpers import RESULTS_CSV, append_result, read_results, iter_csv_rows

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "EXPERIMENTS_DIR",
    "OUTPUTS_DIR",
    "NOTEBOOKS_DIR",
    "RESULTS_CSV",
    "append_result",
    "read_results",
    "iter_csv_rows",
]
