"""D2: Metrics module.

Computes fold-level, registry-level, paired, trial-like, and stress metrics
from OOF predictions against the frozen baseline store (D1).

All C-indices are Harrell's C with higher score meaning higher risk.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .cindex import cindex
from .folds import trial_shift


class BaselineMetrics:
    """Compute D2 metrics from OOF predictions against the frozen baseline store.

    Parameters
    ----------
    folds_df : pd.DataFrame
        Columns USUBJID, repeat, fold (from experiments/baseline/folds.parquet).
    T : np.ndarray
        Time-to-event array, indexed by patient row position.
    E : np.ndarray
        Event indicator array, indexed by patient row position.
    trial_like_mask : np.ndarray
        Boolean array, True for trial-like patients, indexed by patient row position.
    baseline_oof : np.ndarray, optional
        (n_train, n_repeats) array of baseline OOF predictions.
    ids : np.ndarray, optional
        USUBJID per row position, used to map folds_df USUBJID -> row index.
    """

    def __init__(
        self,
        folds_df: pd.DataFrame,
        T: np.ndarray,
        E: np.ndarray,
        trial_like_mask: np.ndarray,
        baseline_oof: Optional[np.ndarray] = None,
        ids: Optional[np.ndarray] = None,
    ):
        self.folds_df = folds_df.reset_index(drop=True)
        self.T = np.asarray(T, dtype=float)
        self.E = np.asarray(E, dtype=int)
        self.trial_like_mask = np.asarray(trial_like_mask, dtype=bool)
        self.baseline_oof = (
            None if baseline_oof is None else np.asarray(baseline_oof, dtype=float)
        )
        self.n_repeats = int(self.folds_df["repeat"].max()) + 1
        self.n_folds = int(self.folds_df["fold"].max()) + 1
        self.n_pairs = self.n_repeats * self.n_folds

        if ids is not None:
            self.id_to_row = {uid: i for i, uid in enumerate(np.asarray(ids))}
        else:
            unique_ids = self.folds_df["USUBJID"].unique()
            self.id_to_row = {uid: i for i, uid in enumerate(unique_ids)}

    # ------------------------------------------------------------------ #
    # Core: fold_c matrix  (n_repeats x n_folds)
    # ------------------------------------------------------------------ #

    def _fold_c_matrix(self, oof: np.ndarray) -> np.ndarray:
        """Return (n_repeats, n_folds) matrix of per-fold C-indices."""
        fc = np.full((self.n_repeats, self.n_folds), np.nan)
        for (r, f), group in self.folds_df.groupby(["repeat", "fold"]):
            r, f = int(r), int(f)
            row_idx = np.array([self.id_to_row[uid] for uid in group["USUBJID"]])
            fc[r, f] = cindex(self.T[row_idx], self.E[row_idx], oof[row_idx, r])
        return fc

    # ------------------------------------------------------------------ #
    # OOF-based metrics
    # ------------------------------------------------------------------ #

    def _compute_oof_metrics(self, new_oof: np.ndarray) -> dict:
        new_oof = np.asarray(new_oof, dtype=float)

        # --- fold_c for new model ---
        fold_c_new = self._fold_c_matrix(new_oof)

        # --- registry_c: mean over repeats of C on full OOF vector ---
        n_train = len(self.T)
        repeat_cs = []
        for r in range(self.n_repeats):
            repeat_cs.append(cindex(self.T, self.E, new_oof[:, r]))
        registry_c = float(np.nanmean(repeat_cs))
        registry_c_sd = float(np.nanstd(repeat_cs, ddof=1)) if len(repeat_cs) > 1 else float("nan")

        # --- paired delta vs baseline ---
        result = {
            "fold_c": fold_c_new,
            "registry_c": registry_c,
            "registry_c_sd": registry_c_sd,
            "n_pairs": self.n_pairs,
        }

        if self.baseline_oof is not None:
            fold_c_base = self._fold_c_matrix(self.baseline_oof)
            delta = fold_c_new - fold_c_base  # (n_repeats, n_folds)
            paired_delta = float(np.nanmean(delta))

            # paired_delta_se: average deltas within each repeat, then sd / sqrt(n_repeats)
            repeat_delta_means = np.nanmean(delta, axis=1)
            paired_delta_se = float(
                np.nanstd(repeat_delta_means, ddof=1) / np.sqrt(self.n_repeats)
            )

            wins = int(np.nansum(delta > 0))

            result["paired_delta"] = paired_delta
            result["paired_delta_se"] = paired_delta_se
            result["wins"] = wins
            result["fold_c_baseline"] = fold_c_base

        # --- trial_like_c ---
        tl_indices = np.where(self.trial_like_mask)[0]
        n_tl_rows = int(len(tl_indices))
        n_tl_events = int(self.E[tl_indices].sum()) if n_tl_rows > 0 else 0

        if n_tl_rows > 0 and n_tl_events >= 2:
            tl_repeat_cs = []
            for r in range(self.n_repeats):
                tl_repeat_cs.append(
                    cindex(self.T[tl_indices], self.E[tl_indices], new_oof[tl_indices, r])
                )
            trial_like_c = float(np.nanmean(tl_repeat_cs))
        else:
            trial_like_c = float("nan")

        if n_tl_events < 30:
            warnings.warn(
                f"trial_like_c has only {n_tl_events} events (< 30); C-index may be unstable",
                stacklevel=2,
            )

        result["trial_like_c"] = trial_like_c
        result["trial_like_rows"] = n_tl_rows
        result["trial_like_events"] = n_tl_events

        if self.baseline_oof is not None and not np.isnan(trial_like_c):
            # baseline trial_like_c
            base_tl_repeat_cs = []
            for r in range(self.n_repeats):
                base_tl_repeat_cs.append(
                    cindex(
                        self.T[tl_indices],
                        self.E[tl_indices],
                        self.baseline_oof[tl_indices, r],
                    )
                )
            baseline_tl_c = float(np.nanmean(base_tl_repeat_cs))
            result["trial_like_delta"] = trial_like_c - baseline_tl_c

        return result

    # ------------------------------------------------------------------ #
    # Stress metrics (require model_factory + F)
    # ------------------------------------------------------------------ #

    def _compute_stress_c(
        self,
        model_factory: Callable[[], object],
        F: pd.DataFrame,
    ) -> float:
        """Port of the notebook's trial-shift stress test.

        In each held-out fold: fit the model on training data, apply
        :func:`trial_shift` to the validation features (schedule counts set to
        train 90th percentile; SAE/CTC/MH/CM counts inflated by Poisson noise),
        predict on the shifted frame, and compute Harrell's C on the
        trial-like subset of that fold.

        Returns the mean over repeats of per-repeat C.
        """
        T = self.T
        E = self.E
        tl = self.trial_like_mask
        stress_by_repeat: dict[int, list[float]] = {r: [] for r in range(self.n_repeats)}

        # Build (repeat, fold) -> (tr, va) index lists from folds_df
        fold_splits: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for (r, f), group in self.folds_df.groupby(["repeat", "fold"]):
            r, f = int(r), int(f)
            all_va = np.array([self.id_to_row[uid] for uid in group["USUBJID"]])
            # Train = all patients not in this fold's validation set
            all_idx = np.arange(len(T))
            tr = np.setdiff1d(all_idx, all_va)
            fold_splits[(r, f)] = (tr, all_va)

        call_counter = 0
        for (r, f), (tr, va) in fold_splits.items():
            m = model_factory()
            m.fit(F.iloc[tr], T[tr], E[tr])

            v2 = va[tl[va]]
            if len(v2) > 1:
                shifted = trial_shift(F.iloc[v2], F.iloc[tr], seed=r * 100 + call_counter)
                p2 = m.predict(shifted)
                stress_by_repeat[r].append(cindex(T[v2], E[v2], p2))
                call_counter += 1

        repeat_means = [
            float(np.mean(vals)) if vals else float("nan")
            for vals in stress_by_repeat.values()
        ]
        return float(np.nanmean(repeat_means))

    def _compute_stress_shift_c(
        self,
        model_factory: Callable[[], object],
        F: pd.DataFrame,
    ) -> float:
        """Mechanism-check stress test.

        In each held-out fold: fit the model on training data, then for each
        numeric column add 0.25 * sd_train(col) to a seeded random half of the
        validation rows, predict on the perturbed frame, and compute Harrell's
        C on the trial-like subset.

        Returns the mean over repeats of per-repeat C.
        """
        T = self.T
        E = self.E
        tl = self.trial_like_mask
        rng = np.random.default_rng(0)
        stress_by_repeat: dict[int, list[float]] = {r: [] for r in range(self.n_repeats)}

        fold_splits: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for (r, f), group in self.folds_df.groupby(["repeat", "fold"]):
            r, f = int(r), int(f)
            all_va = np.array([self.id_to_row[uid] for uid in group["USUBJID"]])
            all_idx = np.arange(len(T))
            tr = np.setdiff1d(all_idx, all_va)
            fold_splits[(r, f)] = (tr, all_va)

        numeric_cols = F.select_dtypes(include="number").columns.tolist()
        col_sd = F[numeric_cols].std() if numeric_cols else pd.Series(dtype=float)

        call_counter = 0
        for (r, f), (tr, va) in fold_splits.items():
            m = model_factory()
            m.fit(F.iloc[tr], T[tr], E[tr])

            v2 = va[tl[va]]
            if len(v2) > 1 and len(numeric_cols) > 0:
                X_pert = F.iloc[v2].copy()
                half = rng.choice(len(v2), size=len(v2) // 2, replace=False)
                for c in numeric_cols:
                    sd = col_sd.get(c, 0.0)
                    if sd > 0:
                        X_pert.iloc[half, X_pert.columns.get_loc(c)] += 0.25 * sd
                p2 = m.predict(X_pert)
                stress_by_repeat[r].append(cindex(T[v2], E[v2], p2))
                call_counter += 1

        repeat_means = [
            float(np.mean(vals)) if vals else float("nan")
            for vals in stress_by_repeat.values()
        ]
        return float(np.nanmean(repeat_means))

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def compute(
        self,
        new_oof: Optional[np.ndarray] = None,
        model_factory: Optional[Callable[[], object]] = None,
        F: Optional[pd.DataFrame] = None,
        baseline_stress_c: Optional[float] = None,
        baseline_stress_shift_c: Optional[float] = None,
    ) -> dict:
        """Compute all applicable D2 metrics.

        Parameters
        ----------
        new_oof : np.ndarray, optional
            (n_train, n_repeats) OOF predictions for the model under test.
        model_factory : callable, optional
            No-arg callable returning a fresh unfitted estimator. Required for
            stress_c and stress_shift_c.
        F : pd.DataFrame, optional
            Feature frame. Required for stress_c and stress_shift_c.
        baseline_stress_c : float, optional
            Baseline stress_c for computing stress_delta.
        baseline_stress_shift_c : float, optional
            Baseline stress_shift_c for computing stress_shift_delta.

        Returns
        -------
        dict with keys: fold_c, registry_c, registry_c_sd, n_pairs, and when
        baseline_oof is set: paired_delta, paired_delta_se, wins,
        fold_c_baseline. Always: trial_like_c, trial_like_rows,
        trial_like_events, trial_like_delta (when baseline_oof is set).
        When model_factory and F are given: stress_c, stress_shift_c, and
        stress_delta / stress_shift_delta when the corresponding baseline is
        given.
        """
        result: dict = {}

        if new_oof is not None:
            result.update(self._compute_oof_metrics(new_oof))

        if model_factory is not None and F is not None:
            stress_c = self._compute_stress_c(model_factory, F)
            stress_shift_c = self._compute_stress_shift_c(model_factory, F)
            result["stress_c"] = stress_c
            result["stress_shift_c"] = stress_shift_c
            if baseline_stress_c is not None:
                result["stress_delta"] = stress_c - baseline_stress_c
            if baseline_stress_shift_c is not None:
                result["stress_shift_delta"] = stress_shift_c - baseline_stress_shift_c

        return result
