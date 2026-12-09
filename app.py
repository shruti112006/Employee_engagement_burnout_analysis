"""Streamlit frontend. Run:  streamlit run app.py

Reads only the KPI dataset contract from src/kpis.py, so it can be developed
in parallel with the Day 3 analysis work.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import charts  # noqa: E402
from filters import (OVERTIME_OPTIONS, apply_filters, low_engagement_alerts,  # noqa: E402
                     priority_areas)
from kpis import build_kpi_dataset, kpi_by_group, kpi_summary  # noqa: E402

st.set_page_config(page_title="Engagement & Burnout Diagnostic", page_icon="📊", layout="wide")


@st.cache_data(show_spinner="Preparing data...")
def load_data():
    return build_kpi_dataset(save=False)


df = load_data()

# ------------------------- Sidebar -------------------------
st.sidebar.title("Filters")
all_depts = sorted(df["Department"].unique())
sel_depts = st.sidebar.multiselect("Department", all_depts, default=all_depts)

role_opts = sorted(df[df["Department"].isin(sel_depts)]["JobRole"].unique())
sel_roles = st.sidebar.multiselect("Job role", role_opts, default=role_opts)

overtime = st.sidebar.radio("Overtime", OVERTIME_OPTIONS, horizontal=False)

t_min, t_max = int(df["YearsAtCompany"].min()), int(df["YearsAtCompany"].max())
tenure = st.sidebar.slider("Tenure at company (years)", t_min, t_max, (t_min, t_max))

threshold = st.sidebar.slider("Low-engagement threshold (Engagement Index)", 0, 100, 50,
                              help="Employees scoring below this are flagged as low engagement.")

fdf = apply_filters(df, sel_depts, sel_roles, overtime, tenure)

# ------------------------- Header -------------------------
st.title("Employee Engagement, Satisfaction & Burnout Diagnostic")
st.caption("Palo Alto Networks | early-warning view for HR")

if fdf.empty:
    st.warning("No employees match the current filters. Widen the filters in the sidebar.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "Engagement Health", "Burnout Risk", "Role & Career Stage", "Manager Action Panel"])

# ------------------------- 1. Engagement Health -------------------------
with tab1:
    k = kpi_summary(fdf)
    c = st.columns(5)
    c[0].metric("Employees", f"{k['employees']:,}")
    c[1].metric("Engagement Index", f"{k['engagement_index']:.1f}")
    c[2].metric("Work-Life Balance Index", f"{k['wlb_index']:.1f}")
    c[3].metric("Satisfaction Stability", f"{k['satisfaction_stability']:.1f}")
    c[4].metric("Workload Stress", f"{k['workload_stress']:.1f}")

    left, right = st.columns(2)
    left.plotly_chart(charts.engagement_histogram(fdf, threshold), use_container_width=True)
    right.plotly_chart(charts.satisfaction_distribution(fdf), use_container_width=True)
    st.caption("Index scales: 0-100. Stability: 100 = all four ratings identical. "
               "Workload stress: overtime + travel intensity.")

# ------------------------- 2. Burnout Risk -------------------------
with tab2:
    k = kpi_summary(fdf)
    c = st.columns(3)
    c[0].metric("High burnout risk", f"{k['burnout_high_pct']:.1f}%")
    c[1].metric("Medium burnout risk", f"{k['burnout_medium_pct']:.1f}%")
    c[2].metric("Overtime employees", f"{(fdf['OverTime'] == 'Yes').mean() * 100:.1f}%")

    left, right = st.columns(2)
    left.plotly_chart(charts.burnout_level_bar(fdf), use_container_width=True)
    right.plotly_chart(charts.overtime_wlb_heatmap(fdf), use_container_width=True)

    seg = st.radio("High-risk segments by", ["Department", "JobRole"], horizontal=True)
    st.plotly_chart(charts.burnout_mix_chart(fdf, seg, f"Burnout mix by {seg}"),
                    use_container_width=True)
    st.caption("Burnout rule: Overtime = Yes and/or Work-Life Balance <= 2. "
               "Both = High, one = Medium, none = Low.")

# ------------------------- 3. Role & Career Stage -------------------------
with tab3:
    left, right = st.columns(2)
    left.plotly_chart(charts.engagement_by_group(fdf, "JobRole", "Engagement by job role"),
                      use_container_width=True)
    right.plotly_chart(charts.engagement_by_group(fdf, "JobLevel", "Engagement by job level",
                                                  horizontal=False), use_container_width=True)
    left, right = st.columns(2)
    left.plotly_chart(charts.tenure_engagement_line(
        fdf, "YearsAtCompany", "Engagement by years at company"), use_container_width=True)
    right.plotly_chart(charts.tenure_engagement_line(
        fdf, "YearsInCurrentRole", "Engagement by years in current role"),
        use_container_width=True)
    st.subheader("KPIs by role")
    st.dataframe(kpi_by_group(fdf, "JobRole"), use_container_width=True)
    # DAY 3 PLUG-IN: stagnation-linked disengagement table from src/analysis.py goes here.

# ------------------------- 4. Manager Action Panel -------------------------
with tab4:
    alerts = low_engagement_alerts(fdf, threshold)
    c = st.columns(3)
    c[0].metric(f"Employees below {threshold}", f"{len(alerts):,}")
    c[1].metric("...of which High burnout", f"{(alerts['BurnoutRiskLevel'] == 'High').sum():,}")
    c[2].metric("Share of filtered staff", f"{len(alerts) / len(fdf) * 100:.1f}%")

    st.subheader("Priority intervention areas")
    grp = st.radio("Group by", ["Department", "JobRole"], horizontal=True, key="prio_grp")
    st.dataframe(priority_areas(fdf, threshold, grp), use_container_width=True, hide_index=True)

    st.subheader("Low-engagement alerts")
    st.caption("Sorted by burnout risk, then lowest engagement. 'Weakest dimension' is the "
               "lowest-rated area for that employee, a starting point for the conversation.")
    st.dataframe(alerts, use_container_width=True)
    st.download_button("Download alerts (CSV)", alerts.to_csv().encode("utf-8"),
                       file_name="low_engagement_alerts.csv", mime="text/csv")
