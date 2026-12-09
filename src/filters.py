"""Frontend data logic (pure pandas, no Streamlit/Plotly) so it can be unit-tested.

The frontend depends ONLY on the columns produced by kpis.build_kpi_dataset().
That is the contract that lets backend (Day 3 analysis) and frontend work in parallel.
"""
import pandas as pd

from config import ENGAGEMENT_COLS

OVERTIME_OPTIONS = ("All", "Overtime only", "No overtime")
TENURE_BINS = [-1, 1, 3, 5, 10, 20, 100]
TENURE_LABELS = ["0-1", "2-3", "4-5", "6-10", "11-20", "21+"]
DIMENSION_LABELS = {
    "JobInvolvement": "Job Involvement",
    "JobSatisfaction": "Job Satisfaction",
    "EnvironmentSatisfaction": "Environment Satisfaction",
    "RelationshipSatisfaction": "Relationship Satisfaction",
}


# ---------- Sidebar filters ----------
def apply_filters(df, departments=None, roles=None, overtime="All", tenure=None):
    """Return the filtered slice. None / empty-list means 'no restriction'
    only for tenure; an empty departments/roles list means nothing selected."""
    out = df
    if departments is not None:
        out = out[out["Department"].isin(departments)]
    if roles is not None:
        out = out[out["JobRole"].isin(roles)]
    if overtime == "Overtime only":
        out = out[out["OverTime"] == "Yes"]
    elif overtime == "No overtime":
        out = out[out["OverTime"] == "No"]
    if tenure is not None:
        lo, hi = tenure
        out = out[out["YearsAtCompany"].between(lo, hi)]
    return out


# ---------- Tables used by charts ----------
def add_tenure_bucket(df, col="YearsAtCompany"):
    out = df.copy()
    out["TenureBucket"] = pd.cut(out[col], bins=TENURE_BINS, labels=TENURE_LABELS)
    return out


def tenure_engagement_table(df, col="YearsAtCompany"):
    """Average engagement and headcount per tenure bucket."""
    b = add_tenure_bucket(df, col)
    return (b.groupby("TenureBucket", observed=True)
              .agg(Employees=("EngagementIndex", "size"),
                   EngagementIndex=("EngagementIndex", "mean"))
              .reset_index())


def overtime_wlb_matrix(df):
    """Headcount grid: OverTime (rows) x WorkLifeBalance 1-4 (columns)."""
    m = pd.crosstab(df["OverTime"], df["WorkLifeBalance"])
    return m.reindex(index=["No", "Yes"], columns=[1, 2, 3, 4], fill_value=0)


def rating_distribution(df):
    """% of employees giving each 1-4 rating, per engagement dimension (long format)."""
    rows = []
    for c in ENGAGEMENT_COLS:
        share = df[c].value_counts(normalize=True).reindex([1, 2, 3, 4], fill_value=0) * 100
        for rating, pct in share.items():
            rows.append({"Dimension": DIMENSION_LABELS[c], "Rating": int(rating), "Percent": pct})
    return pd.DataFrame(rows)


def burnout_mix_by_group(df, group_col):
    """% Low/Medium/High burnout within each group (long format)."""
    ct = (pd.crosstab(df[group_col], df["BurnoutRiskLevel"], normalize="index") * 100)
    ct = ct.reindex(columns=["Low", "Medium", "High"], fill_value=0)
    return ct.reset_index().melt(id_vars=group_col, var_name="BurnoutRiskLevel", value_name="Percent")


# ---------- Manager Action Panel ----------
def weakest_dimension(df):
    """Name of each employee's lowest-scoring engagement dimension."""
    norm = df[[f"{c}_100" for c in ENGAGEMENT_COLS]]
    names = norm.idxmin(axis=1).str.replace("_100", "", regex=False)
    return names.map(DIMENSION_LABELS)


def low_engagement_alerts(df, threshold):
    """Employees below the engagement threshold; High burnout first, then lowest score."""
    low = df[df["EngagementIndex"] < threshold].copy()
    low["WeakestDimension"] = weakest_dimension(low)
    low["_b"] = low["BurnoutRiskScore"]
    low = low.sort_values(["_b", "EngagementIndex"], ascending=[False, True])
    cols = ["Department", "JobRole", "JobLevel", "YearsAtCompany", "OverTime",
            "WorkLifeBalance", "EngagementIndex", "BurnoutRiskLevel", "WeakestDimension"]
    out = low[cols].copy()
    out["EngagementIndex"] = out["EngagementIndex"].round(1)
    return out


def priority_areas(df, threshold, group_col, min_size=10):
    """Rank groups by share of low-engagement employees (ignores tiny groups)."""
    g = df.assign(_low=df["EngagementIndex"] < threshold,
                  _high=df["BurnoutRiskLevel"] == "High").groupby(group_col, observed=True)
    out = pd.DataFrame({
        "Employees": g.size(),
        "LowEngagement": g["_low"].sum(),
        "LowEngagementPct": g["_low"].mean() * 100,
        "HighBurnout": g["_high"].sum(),
        "AvgEngagement": g["EngagementIndex"].mean(),
    })
    out = out[out["Employees"] >= min_size].round(1)
    return out.sort_values(["LowEngagementPct", "LowEngagement"], ascending=False).reset_index()
