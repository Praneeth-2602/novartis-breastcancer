"""Final submission selection (Phase 4).

Two final selections:
  (A) the current 0.71 notebook (or best verified variant) — safe base
  (B) the best robust variant from this plan
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .blend import MemberPrediction, rank_average_blend, select_final_members

from ..utils import RESULTS_CSV, read_results


@dataclass
class FinalSelection:
    safe_base: MemberPrediction        # selection (A)
    robust_variant: MemberPrediction   # selection (B)
    blend_weights: list[float]
    output_dir: Path


def accepted_member_names(results_path: Path = RESULTS_CSV) -> set[str]:
    """Return the set of experiment ``idea`` names that passed acceptance
    (``kept == True``) in ``results.csv``.
    """
    results = read_results(results_path)
    return {str(r["idea"]) for r in results if str(r.get("kept")) == "True"}


def _member_passes_acceptance(member: MemberPrediction, accepted_names: set[str]) -> bool:
    """Decide whether a member passes acceptance by matching its name against
    accepted experiment ideas from ``results.csv``.

    Matches by exact name, or by substring in either direction (member names
    are short slugs like ``penalized_cox``; idea strings are longer like
    ``Phase 3: penalized Cox (L1, alpha=0.1)``). Members with no matching
    accepted experiment are not accepted.
    """
    name = member.name
    return any(name == idea or name in idea or idea in name for idea in accepted_names)


def select_two_submissions(members: list[MemberPrediction],
                           baseline_member: Optional[MemberPrediction] = None,
                           output_dir: Path | str = Path("outputs/submissions")) -> FinalSelection:
    """Pick the two final submissions per the plan.

    (A) Safe base: baseline member if provided, else the best registry-C member
        that passes acceptance.
    (B) Robust variant: the blended rank average over accepted members.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Derive acceptance from results.csv (kept=True). Members without a
    # matching accepted experiment are not accepted.
    accepted_names = accepted_member_names()
    for m in members:
        m.passes_acceptance = _member_passes_acceptance(m, accepted_names)

    accepted = select_final_members(members)

    # (A) safe base: baseline member if provided, else best accepted member.
    # If nothing passes acceptance, fall back to the baseline member so both
    # picks are the safe base (per plan section 4).
    if baseline_member is not None:
        safe_base = baseline_member
    elif accepted:
        safe_base = max(accepted, key=lambda m: float(np.nanmean(m.registry_pred)))
    else:
        safe_base = members[0] if members else baseline_member

    # (B) robust variant: blended rank average over accepted members.
    # If nothing passes acceptance, fall back to the baseline member.
    if accepted:
        robust_pred = rank_average_blend(accepted)
        robust_variant = MemberPrediction(
            name="robust_blend",
            registry_pred=robust_pred,
            passes_acceptance=True,
        )
    elif baseline_member is not None:
        robust_variant = baseline_member
    else:
        robust_variant = members[0] if members else None
        robust_pred = robust_variant.registry_pred if robust_variant is not None else None

    # Learn nested-CV weights as a refinement (equal-weight rank average is
    # the control; weights are optional).
    try:
        from .blend import nested_cv_weights
        # Need y/event for weight learning — skipped here; caller may pass in.
    except Exception:
        pass

    blend_weights = ([1.0 / len(accepted)] * len(accepted)) if accepted else []

    return FinalSelection(
        safe_base=safe_base,
        robust_variant=robust_variant,
        blend_weights=blend_weights,
        output_dir=output_dir,
    )


def write_submission(pred: np.ndarray, ids: pd.Index,
                     path: Path | str, id_col: str = "row_id",
                     score_col: str = "score") -> Path:
    """Write a Kaggle-style submission CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({id_col: np.asarray(ids), score_col: np.asarray(pred)})
    sub.to_csv(path, index=False)
    return path
