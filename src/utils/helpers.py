"""Small shared helpers for reading/writing experiment data."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_CSV = PROJECT_ROOT / "experiments" / "results.csv"


def append_result(row: dict, path: Path = RESULTS_CSV) -> None:
    """Append one experiment row to the results CSV, creating the header if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def read_results(path: Path = RESULTS_CSV) -> list[dict]:
    """Read all experiment rows from the results CSV."""
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def iter_csv_rows(paths: Iterable[Path]) -> Iterable[dict]:
    """Yield dict rows from several CSV files in order."""
    for path in paths:
        with path.open(newline="") as fh:
            yield from csv.DictReader(fh)
