"""Phase 2: literature-driven feature families for HR+/HER2- breast cancer progression.

All families are built strictly from baseline and first-99-day records
(landmark at day 99) and keyed by ``USUBJID``.

Families:
  A. Prior systemic therapy duration & timing (``prior_dur``)
  B. Diagnosis-to-metastatic & prior-modality intervals (``dx_mets``)
  C. Metastatic burden & clinical interactions (``mets_burden``)
  D. Early longitudinal trajectory & volatility (``traj``)
  E. Hand-made clinical risk score (``clinical_risk_score_v2``)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_prior_duration_features(
    base: pd.DataFrame, tabs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Family A: prior systemic therapy duration, gap, and last-line context."""
    idx = base["USUBJID"].values
    out = pd.DataFrame(index=idx)
    m = tabs.get("PriorMED")
    if m is None or len(m) == 0:
        return out

    m = m.copy()
    has_dates = {"PTMEDSTARTDAY", "PTMEDENDDAY"}.issubset(m.columns)
    if has_dates:
        start = pd.to_numeric(m["PTMEDSTARTDAY"], errors="coerce")
        end = pd.to_numeric(m["PTMEDENDDAY"], errors="coerce")
        m["_dur"] = (end - start).clip(lower=0)
        gd = m.groupby("USUBJID")["_dur"]
        out["p2_m_total_dur"] = gd.sum(min_count=1)
        out["p2_m_mean_dur"] = gd.mean()
        out["p2_m_max_dur"] = gd.max()
        out["p2_m_min_dur"] = gd.min()
        out["p2_m_gap_last_end"] = -pd.to_numeric(
            m.groupby("USUBJID")["PTMEDENDDAY"].max(), errors="coerce"
        )
        span = (
            pd.to_numeric(m.groupby("USUBJID")["PTMEDENDDAY"].max(), errors="coerce")
            - pd.to_numeric(m.groupby("USUBJID")["PTMEDSTARTDAY"].min(), errors="coerce")
        )
        out["p2_m_span"] = span.clip(lower=0)

    # Identify most recent prior systemic line per patient by start day
    if "PTMEDSTARTDAY" in m.columns:
        m_sorted = m.sort_values(
            ["USUBJID", "PTMEDSTARTDAY"], ascending=[True, True], na_position="first"
        )
        last_line = m_sorted.groupby("USUBJID").tail(1).set_index("USUBJID")
        if "_dur" in last_line.columns:
            out["p2_m_last_line_dur"] = last_line["_dur"]
        if "PTMEDREAS" in last_line.columns:
            out["p2_m_last_line_prog"] = (last_line["PTMEDREAS"] == 1).astype(float)
        if "PTMEDBRESP" in last_line.columns:
            out["p2_m_last_line_pd"] = (last_line["PTMEDBRESP"] == 4).astype(float)
        if "PTMEDSET" in last_line.columns:
            out["p2_m_last_line_met"] = (last_line["PTMEDSET"] == 3).astype(float)

    n_lines = m.groupby("USUBJID").size()
    if "PTMEDSET" in m.columns:
        n_met = (m["PTMEDSET"] == 3).groupby(m["USUBJID"]).sum()
        out["p2_m_n_met_lines"] = n_met.reindex(idx).fillna(0)
    if "PTMEDREAS" in m.columns:
        n_prog = (m["PTMEDREAS"] == 1).groupby(m["USUBJID"]).sum()
        out["p2_m_prog_ratio"] = (n_prog / n_lines).reindex(idx).fillna(0)

    return out.astype(float)


def build_dx_mets_interval_features(
    base: pd.DataFrame, tabs: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Family B: diagnosis-to-metastatic / prior-modality intervals."""
    idx = base["USUBJID"].values
    b = base.set_index("USUBJID")
    out = pd.DataFrame(index=idx)

    dx_day = pd.to_numeric(b["STAGEINITDAY"], errors="coerce") if "STAGEINITDAY" in b.columns else None
    if dx_day is not None:
        dx_days = (-dx_day).clip(lower=0)
        out["p2_is_late_mets_5y"] = (dx_days > 1825).astype(float).where(dx_days.notna())

    m = tabs.get("PriorMED")
    if m is not None and len(m) > 0 and "PTMEDSTARTDAY" in m.columns:
        first_med = pd.to_numeric(m.groupby("USUBJID")["PTMEDSTARTDAY"].min(), errors="coerce")
        if dx_day is not None:
            out["p2_dx_to_first_med"] = (first_med - dx_day).clip(lower=0)
        if "PTMEDSET" in m.columns:
            met = m[m["PTMEDSET"] == 3]
            if len(met) > 0:
                first_met = pd.to_numeric(
                    met.groupby("USUBJID")["PTMEDSTARTDAY"].min(), errors="coerce"
                )
                if dx_day is not None:
                    dfi = (first_met - dx_day).clip(lower=0)
                    out["p2_dx_to_first_met"] = dfi
                    out["p2_is_short_dfi_2y"] = (dfi < 730).astype(float).where(dfi.notna())

    r = tabs.get("PriorRAD")
    if r is not None and len(r) > 0 and "RADIOSTARTDAY" in r.columns and dx_day is not None:
        first_rad = pd.to_numeric(r.groupby("USUBJID")["RADIOSTARTDAY"].min(), errors="coerce")
        out["p2_dx_to_first_rad"] = (first_rad - dx_day).clip(lower=0)

    s = tabs.get("PriorSUR")
    if s is not None and len(s) > 0 and "SURGERYDAY" in s.columns:
        first_sur = pd.to_numeric(s.groupby("USUBJID")["SURGERYDAY"].min(), errors="coerce")
        last_sur = pd.to_numeric(s.groupby("USUBJID")["SURGERYDAY"].max(), errors="coerce")
        if dx_day is not None:
            out["p2_dx_to_first_sur"] = (first_sur - dx_day).clip(lower=0)
        if m is not None and len(m) > 0 and "PTMEDSTARTDAY" in m.columns:
            last_med_start = pd.to_numeric(
                m.groupby("USUBJID")["PTMEDSTARTDAY"].max(), errors="coerce"
            )
            out["p2_sur_to_last_med"] = (last_med_start - last_sur).clip(lower=0)

    # Number of distinct prior therapy modalities (0..3)
    has_m = pd.Series(0.0, index=idx)
    has_r = pd.Series(0.0, index=idx)
    has_s = pd.Series(0.0, index=idx)
    if m is not None and len(m) > 0:
        has_m.loc[has_m.index.isin(m["USUBJID"].unique())] = 1.0
    if r is not None and len(r) > 0:
        has_r.loc[has_r.index.isin(r["USUBJID"].unique())] = 1.0
    if s is not None and len(s) > 0:
        has_s.loc[has_s.index.isin(s["USUBJID"].unique())] = 1.0
    out["p2_n_modalities"] = has_m + has_r + has_s

    return out.astype(float)


def build_mets_burden_features(
    F_base: pd.DataFrame,
) -> pd.DataFrame:
    """Family C: metastatic burden flags & clinical interactions."""
    out = pd.DataFrame(index=F_base.index)

    nmeta = F_base["p_nmeta"] if "p_nmeta" in F_base.columns else None
    if nmeta is not None:
        out["p2_has_any_mets_loc"] = (nmeta >= 1).astype(float).where(nmeta.notna())
        out["p2_nmeta_ge2"] = (nmeta >= 2).astype(float).where(nmeta.notna())
        out["p2_nmeta_ge3"] = (nmeta >= 3).astype(float).where(nmeta.notna())

    ecog_ref = (
        F_base["e_ECOG_base"]
        if "e_ECOG_base" in F_base.columns
        else F_base.get("e_ECOG_mean")
    )
    if nmeta is not None and ecog_ref is not None:
        out["p2_mets_x_ecog"] = nmeta * ecog_ref

    if nmeta is not None and "p_grade" in F_base.columns:
        out["p2_grade_x_mets"] = F_base["p_grade"] * nmeta

    if nmeta is not None and "p_denovo" in F_base.columns:
        out["p2_denovo_x_nmeta"] = F_base["p_denovo"] * nmeta

    if ecog_ref is not None and "p_age" in F_base.columns:
        out["p2_age_x_ecog"] = F_base["p_age"] * ecog_ref

    rec_cols = [c for c in ("p_rec1", "p_rec2", "p_rec3") if c in F_base.columns]
    if rec_cols:
        out["p2_rec_sum"] = F_base[rec_cols].sum(axis=1, min_count=1)

    return out.astype(float)


def build_trajectory_features(
    F_base: pd.DataFrame,
) -> pd.DataFrame:
    """Family D: early trajectory changes, volatility, and PRO aggregates."""
    out = pd.DataFrame(index=F_base.index)

    # ECOG trajectory
    if "e_ECOG_max" in F_base.columns:
        out["p2_ecog_ge2_any"] = (F_base["e_ECOG_max"] >= 2).astype(float).where(
            F_base["e_ECOG_max"].notna()
        )
    if "e_ECOG_base" in F_base.columns:
        out["p2_ecog_ge2_base"] = (F_base["e_ECOG_base"] >= 2).astype(float).where(
            F_base["e_ECOG_base"].notna()
        )
    if {"e_ECOG_max", "e_ECOG_min"}.issubset(F_base.columns):
        out["p2_ecog_range"] = F_base["e_ECOG_max"] - F_base["e_ECOG_min"]
    if {"e_ECOG_last", "e_ECOG_first"}.issubset(F_base.columns):
        out["p2_ecog_improved"] = (F_base["e_ECOG_last"] < F_base["e_ECOG_first"]).astype(
            float
        ).where(F_base["e_ECOG_last"].notna())

    # Weight & BMI trajectory
    if "v_wpct" in F_base.columns:
        out["p2_wt_loss_5pct"] = (F_base["v_wpct"] <= -5.0).astype(float).where(
            F_base["v_wpct"].notna()
        )
    if {"v_WEIGHT_max", "v_WEIGHT_min", "v_WEIGHT_mean"}.issubset(F_base.columns):
        denom = F_base["v_WEIGHT_mean"].replace(0, np.nan)
        out["p2_wt_range_pct"] = 100.0 * (F_base["v_WEIGHT_max"] - F_base["v_WEIGHT_min"]) / denom
    if {"v_BMI_late", "v_BMI_base"}.issubset(F_base.columns):
        denom = F_base["v_BMI_base"].replace(0, np.nan)
        out["p2_bmi_delta_pct"] = 100.0 * (F_base["v_BMI_late"] - F_base["v_BMI_base"]) / denom
    if "v_BMI_base" in F_base.columns:
        out["p2_bmi_low"] = (F_base["v_BMI_base"] < 18.5).astype(float).where(
            F_base["v_BMI_base"].notna()
        )

    # Vitals pulse pressure & heart rate change
    if {"v_SYSBP_base", "v_DIABP_base"}.issubset(F_base.columns):
        out["p2_pp_base"] = F_base["v_SYSBP_base"] - F_base["v_DIABP_base"]
    if {"v_SYSBP_late", "v_DIABP_late", "v_SYSBP_base", "v_DIABP_base"}.issubset(F_base.columns):
        out["p2_pp_dlate"] = (
            (F_base["v_SYSBP_late"] - F_base["v_DIABP_late"])
            - (F_base["v_SYSBP_base"] - F_base["v_DIABP_base"])
        )
    if {"v_HRTRATE_max", "v_HRTRATE_min"}.issubset(F_base.columns):
        out["p2_hr_range"] = F_base["v_HRTRATE_max"] - F_base["v_HRTRATE_min"]

    # QoL / PRO aggregates
    q_mean_cols = [f"q_SCORE{k}_mean" for k in range(1, 6) if f"q_SCORE{k}_mean" in F_base.columns]
    if q_mean_cols:
        out["p2_q_mean_all"] = F_base[q_mean_cols].mean(axis=1)
    q_dlate_cols = [f"q_SCORE{k}_dlate" for k in range(1, 6) if f"q_SCORE{k}_dlate" in F_base.columns]
    if q_dlate_cols:
        out["p2_q_dlate_mean"] = F_base[q_dlate_cols].mean(axis=1)
    for k in range(1, 6):
        cmax, cmin = f"q_SCORE{k}_max", f"q_SCORE{k}_min"
        if cmax in F_base.columns and cmin in F_base.columns:
            out[f"p2_q_score{k}_range"] = F_base[cmax] - F_base[cmin]

    return out.astype(float)


def build_all_phase2_families(
    base: pd.DataFrame, tabs: dict[str, pd.DataFrame], F_base: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Return a dict mapping family name -> feature DataFrame indexed by USUBJID."""
    return {
        "A_prior_dur": build_prior_duration_features(base, tabs),
        "B_dx_mets": build_dx_mets_interval_features(base, tabs),
        "C_mets_burden": build_mets_burden_features(F_base),
        "D_traj": build_trajectory_features(F_base),
    }


def clinical_risk_score_v2(F: pd.DataFrame) -> pd.Series:
    """Simple hand-made clinical risk score using established prognostic directions.

    Higher score = higher risk of progression. Uses standardized/binary components
    from clinical columns only (no schedule/recording columns).
    """
    components: list[pd.Series] = []

    def z_col(name: str, sign: float = 1.0) -> None:
        if name not in F.columns:
            return
        s = F[name].astype(float)
        sd = s.std(skipna=True)
        if sd is None or not np.isfinite(sd) or sd < 1e-9:
            return
        z = (s - s.mean(skipna=True)) / sd
        components.append(sign * z.fillna(0.0))

    # Higher metastatic burden -> higher risk
    z_col("p_nmeta", +1.0)
    # Higher histological grade -> higher risk
    z_col("p_grade", +1.0)
    # Worse baseline / mean ECOG -> higher risk
    z_col("e_ECOG_base" if "e_ECOG_base" in F.columns else "e_ECOG_mean", +1.0)
    # Early weight loss (negative wpct) -> higher risk
    z_col("v_wpct", -1.0)
    # Prior line ended for progression -> higher risk
    z_col("m_reas_prog", +1.0)
    # More prior metastatic lines -> higher risk
    z_col("m_n", +0.5)
    # Older age -> modest risk direction
    z_col("p_age", +0.3)

    if not components:
        return pd.Series(0.0, index=F.index, dtype=float)
    return sum(components) / len(components)
