"""
KPI layer built on top of the scored dataset.

KPIs (per employee, then aggregated):
  1. Engagement Index            (Day 1)
  2. Burnout Risk Score / Level  overtime + low work-life balance flags
  3. Work-Life Balance Index     WLB rating rescaled to 0-100
  4. Satisfaction Stability      1 - spread across the 4 dimensions (0-100)
  5. Workload Stress Indicator   overtime + travel intensity (0-100)

Run from the project root:  python src/kpis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    BURNOUT_LEVELS, ENGAGEMENT_COLS, LOW_WLB_THRESHOLD, OVERTIME_POINTS,
    PROCESSED_PATH, STRESS_BANDS, TRAVEL_POINTS, TRAVEL_WEIGHT, WLB_COL,
)
from data_prep import build_dataset, normalize_1_4_to_100  # noqa: E402


# ---------- Burnout risk ----------
def add_burnout_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Two flags: OverTime == Yes, WorkLifeBalance <= 2.
    BurnoutRiskScore = number of flags (0-2).
    Level: 0 -> Low, 1 -> Medium, 2 -> High."""
    out = df.copy()
    out["OvertimeFlag"] = (out["OverTime"] == "Yes").astype(int)
    out["LowWLBFlag"] = (out[WLB_COL] <= LOW_WLB_THRESHOLD).astype(int)
    out["BurnoutRiskScore"] = out["OvertimeFlag"] + out["LowWLBFlag"]
    out["BurnoutRiskLevel"] = pd.Categorical(
        out["BurnoutRiskScore"].map(BURNOUT_LEVELS),
        categories=list(BURNOUT_LEVELS.values()), ordered=True)
    return out


# ---------- Work-life balance ----------
def add_wlb_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["WLBIndex"] = normalize_1_4_to_100(out[WLB_COL])
    return out


# ---------- Satisfaction stability ----------
def add_satisfaction_stability(df: pd.DataFrame) -> pd.DataFrame:
    """100 = all four dimensions identical; 0 = maximally spread.
    Uses population std of the four 0-100 scores. The largest possible std for
    values within 0-100 is 50, so stability = 100 * (1 - std / 50)."""
    out = df.copy()
    norm_cols = [f"{c}_100" for c in ENGAGEMENT_COLS]
    spread = out[norm_cols].std(axis=1, ddof=0)
    out["SatisfactionStability"] = 100 * (1 - spread / 50)
    return out


# ---------- Workload stress ----------
def add_workload_stress(df: pd.DataFrame) -> pd.DataFrame:
    """0-100: overtime (0 or 50) + travel (0 / 25 / 50)."""
    out = df.copy()
    ot = (out["OverTime"] == "Yes").astype(float) * OVERTIME_POINTS
    travel = out["BusinessTravel"].map(TRAVEL_WEIGHT).astype(float) * TRAVEL_POINTS
    out["WorkloadStress"] = ot + travel
    bins = [b[0] for b in STRESS_BANDS] + [STRESS_BANDS[-1][1]]
    labels = [b[2] for b in STRESS_BANDS]
    out["WorkloadStressBand"] = pd.cut(
        out["WorkloadStress"], bins=bins, labels=labels, right=False)
    return out


# ---------- Pipeline ----------
def add_all_kpis(df: pd.DataFrame) -> pd.DataFrame:
    for step in (add_burnout_risk, add_wlb_index,
                 add_satisfaction_stability, add_workload_stress):
        df = step(df)
    return df


def build_kpi_dataset(save=True) -> pd.DataFrame:
    df = add_all_kpis(build_dataset(save=False))
    if save:
        PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_PATH, index=False)
    return df


# ---------- Aggregates (reused by the Streamlit app) ----------
def kpi_summary(df: pd.DataFrame) -> dict:
    """Headline KPI cards for any (filtered) slice of employees."""
    n = len(df)
    if n == 0:
        return {k: np.nan for k in (
            "employees", "engagement_index", "burnout_high_pct",
            "burnout_medium_pct", "wlb_index", "satisfaction_stability",
            "workload_stress", "low_engagement_pct")} | {"employees": 0}
    return {
        "employees": n,
        "engagement_index": df["EngagementIndex"].mean(),
        "low_engagement_pct": (df["EngagementBand"] == "Low").mean() * 100,
        "burnout_high_pct": (df["BurnoutRiskLevel"] == "High").mean() * 100,
        "burnout_medium_pct": (df["BurnoutRiskLevel"] == "Medium").mean() * 100,
        "wlb_index": df["WLBIndex"].mean(),
        "satisfaction_stability": df["SatisfactionStability"].mean(),
        "workload_stress": df["WorkloadStress"].mean(),
    }


def kpi_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """KPI table by any grouping column (Department, JobRole, ...)."""
    g = df.groupby(group_col, observed=True)
    return pd.DataFrame({
        "Employees": g.size(),
        "EngagementIndex": g["EngagementIndex"].mean(),
        "HighBurnoutPct": g["BurnoutRiskLevel"].apply(lambda s: (s == "High").mean() * 100),
        "WLBIndex": g["WLBIndex"].mean(),
        "SatisfactionStability": g["SatisfactionStability"].mean(),
        "WorkloadStress": g["WorkloadStress"].mean(),
    }).round(2).sort_values("EngagementIndex")


if __name__ == "__main__":
    df = build_kpi_dataset()
    print("HEADLINE KPIs")
    for k, v in kpi_summary(df).items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
    print("\nBurnout risk levels:\n", df["BurnoutRiskLevel"].value_counts().sort_index().to_string())
    print("\nWorkload stress bands:\n", df["WorkloadStressBand"].value_counts().sort_index().to_string())
    print("\nKPIs by Department:\n", kpi_by_group(df, "Department").to_string())
    print("\nKPIs by Job Role:\n", kpi_by_group(df, "JobRole").to_string())
    print(f"\nSaved -> {PROCESSED_PATH}")
