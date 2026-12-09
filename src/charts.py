"""Plotly figure builders. Each takes a (filtered) DataFrame or summary table and
returns a Figure. Kept free of Streamlit so charts can be reused or exported.

All styling lives in the THEME section, so a look-and-feel change is a one-place edit.
Backgrounds are transparent and gridlines semi-transparent grey, so charts read well in
both Streamlit light and dark themes.
"""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from filters import (burnout_mix_by_group, overtime_wlb_matrix,
                     rating_distribution, tenure_engagement_table)

# =============================== THEME ===============================
PRIMARY = "#1d6fa5"      # main data color
WARN = "#e76f51"         # "below average" highlight
BAD = "#d62828"          # threshold / worst case
MUTED = "#8a94a0"        # reference lines
GRID = "rgba(128,128,128,0.25)"

BURNOUT_COLORS = {"Low": "#2a9d8f", "Medium": "#e9c46a", "High": "#d62828"}
RATING_LABELS = {1: "1 (low)", 2: "2", 3: "3", 4: "4 (high)"}
RATING_COLORS = {RATING_LABELS[1]: "#d62828", RATING_LABELS[2]: "#f4a261",
                 RATING_LABELS[3]: "#8ecae6", RATING_LABELS[4]: "#1d6fa5"}

NICE_LABELS = {
    "EngagementIndex": "Avg engagement index (0-100)",
    "MeanEngagement": "Mean engagement index (0-100)",
    "WLBIndex": "Avg work-life balance index (0-100)",
    "HighBurnoutPct": "% high burnout risk",
    "LowEngagementPct": "% low engagement",
    "AttritionPct": "Attrition %",
}
HIGHER_IS_WORSE = {"HighBurnoutPct", "LowEngagementPct", "AttritionPct"}
LOWER_IS_WORSE = {"EngagementIndex", "MeanEngagement", "WLBIndex"}


def _tidy(fig, height=360, grid="y"):
    """Apply the shared look to every chart. grid = which axis gets gridlines."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=20, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(x=0, xanchor="left", font=dict(size=16)),
        legend=dict(title=dict(text=""), orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1),
        hoverlabel=dict(font_size=13),
        uniformtext=dict(minsize=9, mode="hide"),
    )
    fig.update_xaxes(showgrid=(grid == "x"), gridcolor=GRID, linecolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=(grid == "y"), gridcolor=GRID, linecolor=GRID, zeroline=False)
    return fig


# =============================== OVERVIEW ===============================
def engagement_histogram(df, threshold):
    mean = df["EngagementIndex"].mean()
    fig = px.histogram(df, x="EngagementIndex", nbins=20,
                       title=f"Engagement Index distribution (average {mean:.1f})",
                       labels={"EngagementIndex": "Engagement Index (0-100)"},
                       color_discrete_sequence=[PRIMARY])
    fig.update_traces(xbins=dict(start=0, end=100, size=5),
                      marker_line_width=1, marker_line_color="white",
                      hovertemplate="Index around %{x}<br>Employees: %{y}<extra></extra>")
    fig.add_vrect(x0=0, x1=threshold, fillcolor=BAD, opacity=0.08, line_width=0, layer="below")
    fig.add_vline(x=threshold, line_dash="dash", line_color=BAD,
                  annotation_text=f"Threshold {threshold}", annotation_position="top left")
    fig.add_vline(x=mean, line_dash="dot", line_color=MUTED)
    fig.update_xaxes(range=[0, 100], dtick=10)
    fig.update_yaxes(title="Employees")
    return _tidy(fig)


def satisfaction_distribution(df):
    d = rating_distribution(df)
    d["Rating"] = d["Rating"].map(RATING_LABELS)
    order = [RATING_LABELS[i] for i in (1, 2, 3, 4)]
    fig = px.bar(d, y="Dimension", x="Percent", color="Rating", orientation="h",
                 barmode="stack", text="Percent", color_discrete_map=RATING_COLORS,
                 category_orders={"Rating": order},
                 title="How employees rated each dimension")
    fig.update_traces(texttemplate="%{x:.0f}%", textposition="inside",
                      hovertemplate="%{y}<br>Rating %{fullData.name}: %{x:.1f}%<extra></extra>")
    dark_text = {order[1], order[2]}  # orange and light-blue segments need dark labels
    fig.for_each_trace(lambda t: t.update(
        textfont_color="#1b1b1b" if t.name in dark_text else "white"))
    fig.update_xaxes(title="% of employees", range=[0, 100])
    fig.update_yaxes(title="")
    return _tidy(fig, grid="x")


# =============================== BURNOUT ===============================
def burnout_level_bar(df):
    levels = ["Low", "Medium", "High"]
    counts = df["BurnoutRiskLevel"].value_counts().reindex(levels).fillna(0).astype(int)
    total = int(counts.sum())
    d = pd.DataFrame({"BurnoutRiskLevel": levels, "Employees": counts.values})
    d["Label"] = [f"{n:,} ({n / total * 100:.1f}%)" if total else "0" for n in d["Employees"]]
    fig = px.bar(d, x="BurnoutRiskLevel", y="Employees", color="BurnoutRiskLevel",
                 color_discrete_map=BURNOUT_COLORS, text="Label",
                 title="Employees by burnout risk level")
    fig.update_traces(textposition="outside", cliponaxis=False,
                      hovertemplate="%{x} risk<br>Employees: %{y:,}<extra></extra>")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title="Employees", range=[0, max(d["Employees"].max() * 1.2, 1)])
    fig.update_xaxes(title="")
    return _tidy(fig)


def overtime_wlb_heatmap(df):
    m = overtime_wlb_matrix(df)
    fig = px.imshow(m.values, x=[str(c) for c in m.columns],
                    y=["No overtime", "Overtime"], text_auto=True,
                    color_continuous_scale="Reds", aspect="auto",
                    title="Overtime x Work-Life Balance (employees)")
    fig.update_traces(xgap=3, ygap=3,
                      hovertemplate="%{y}<br>Work-life balance %{x}<br>"
                                    "Employees: %{z}<extra></extra>")
    fig.update_xaxes(title="Work-life balance rating (1 = poor, 4 = excellent)", side="bottom")
    fig.update_layout(coloraxis_showscale=False)
    return _tidy(fig, 300, grid="none")


def burnout_mix_chart(df, group_col, title):
    d = burnout_mix_by_group(df, group_col)
    # Highest High-burnout share at the top of the chart (plotly draws first category at bottom)
    high = d[d["BurnoutRiskLevel"] == "High"].set_index(group_col)["Percent"].sort_values()
    fig = px.bar(d, y=group_col, x="Percent", color="BurnoutRiskLevel", orientation="h",
                 barmode="stack", text="Percent", color_discrete_map=BURNOUT_COLORS,
                 category_orders={"BurnoutRiskLevel": ["Low", "Medium", "High"]},
                 title=title)
    fig.update_traces(texttemplate="%{x:.0f}%", textposition="inside",
                      hovertemplate="%{y}<br>%{fullData.name} risk: %{x:.1f}%<extra></extra>")
    fig.for_each_trace(lambda t: t.update(
        textfont_color="#1b1b1b" if t.name == "Medium" else "white"))
    fig.update_yaxes(title="", categoryorder="array", categoryarray=list(high.index))
    fig.update_xaxes(title="% of employees", range=[0, 100])
    return _tidy(fig, 380, grid="x")


# =============================== ROLE & CAREER ===============================
def engagement_by_group(df, group_col, title, horizontal=True):
    avg = df["EngagementIndex"].mean()
    d = (df.groupby(group_col, observed=True)["EngagementIndex"].mean()
           .round(1).reset_index())
    d["Status"] = ["Below average" if v < avg else "At or above average"
                   for v in d["EngagementIndex"]]
    colors = {"Below average": WARN, "At or above average": PRIMARY}
    if horizontal:
        d = d.sort_values("EngagementIndex", ascending=False)   # lowest ends up on top
        fig = px.bar(d, y=group_col, x="EngagementIndex", orientation="h", color="Status",
                     color_discrete_map=colors, text="EngagementIndex", title=title)
        fig.add_vline(x=avg, line_dash="dash", line_color=MUTED,
                      annotation_text=f"Average {avg:.1f}", annotation_position="top")
        fig.update_xaxes(range=[0, 100], title="Avg engagement index (0-100)")
        fig.update_yaxes(title="")
        grid = "x"
    else:
        d[group_col] = d[group_col].astype(str)
        d = d.sort_values(group_col)
        fig = px.bar(d, x=group_col, y="EngagementIndex", color="Status",
                     color_discrete_map=colors, text="EngagementIndex", title=title)
        fig.add_hline(y=avg, line_dash="dash", line_color=MUTED,
                      annotation_text=f"Average {avg:.1f}", annotation_position="top right")
        fig.update_yaxes(range=[0, 100], title="Avg engagement index (0-100)")
        fig.update_xaxes(title="")
        grid = "y"
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
    return _tidy(fig, grid=grid)


def tenure_engagement_line(df, col, title):
    t = tenure_engagement_table(df, col)
    avg = df["EngagementIndex"].mean()
    t["Label"] = t["TenureBucket"].astype(str) + "<br>n=" + t["Employees"].astype(str)
    fig = px.line(t, x="Label", y="EngagementIndex", markers=True, text="EngagementIndex",
                  title=title, color_discrete_sequence=[PRIMARY])
    fig.update_traces(texttemplate="%{y:.1f}", textposition="top center",
                      line_width=3, marker_size=9,
                      hovertemplate="%{x}<br>Avg engagement: %{y:.1f}<extra></extra>")
    fig.add_hline(y=avg, line_dash="dash", line_color=MUTED,
                  annotation_text=f"Average {avg:.1f}", annotation_position="bottom right")
    lo, hi = t["EngagementIndex"].min(), t["EngagementIndex"].max()
    pad = max(5.0, (hi - lo) * 0.6)
    fig.update_yaxes(range=[max(0, lo - pad), min(100, hi + pad)],
                     title="Avg engagement index")
    fig.update_xaxes(title="Years (n = employees)")
    return _tidy(fig)


# =============================== ANALYSIS CHARTS ===============================
def metric_bar(table, x, y, title, y_title=None):
    """One-metric bar chart for any analysis.py summary table. The 'worst' bar is
    highlighted: highest for risk metrics (burnout, attrition), lowest for score metrics."""
    d = table.copy()
    d[x] = d[x].astype(str)
    is_pct = y.endswith("Pct")
    fig = px.bar(d, x=x, y=y, text=y, title=title, color_discrete_sequence=[PRIMARY])

    vals = d[y]
    if vals.nunique() > 1:
        if y in HIGHER_IS_WORSE:
            worst = vals.max()
        elif y in LOWER_IS_WORSE:
            worst = vals.min()
        else:
            worst = None
        if worst is not None:
            fig.update_traces(marker_color=[WARN if v == worst else PRIMARY for v in vals])

    fig.update_traces(texttemplate="%{text:.1f}" + ("%" if is_pct else ""),
                      textposition="outside", cliponaxis=False)
    top = vals.max()
    ymax = top * 1.2 if pd.notna(top) and top > 0 else 1
    fig.update_yaxes(title=y_title or NICE_LABELS.get(y, y), range=[0, ymax])
    fig.update_xaxes(title="")
    return _tidy(fig, 320)


def stagnation_level_chart(table):
    d = table.melt(id_vars="JobLevel", value_vars=["EngagementStagnant", "EngagementProgressing"],
                   var_name="Group", value_name="EngagementIndex")
    d["JobLevel"] = d["JobLevel"].astype(str)
    d["Group"] = d["Group"].str.replace("Engagement", "", regex=False)
    fig = px.bar(d, x="JobLevel", y="EngagementIndex", color="Group", barmode="group",
                 text="EngagementIndex", title="Engagement: stagnant vs progressing, by job level",
                 color_discrete_map={"Stagnant": WARN, "Progressing": PRIMARY},
                 category_orders={"Group": ["Stagnant", "Progressing"]})
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, 100], title="Avg engagement index (0-100)")
    fig.update_xaxes(title="Job level")
    return _tidy(fig, 340)


def overtime_wlb_engagement_heatmap(table):
    t = table.copy()
    t["WorkLifeBalance"] = t["WorkLifeBalance"].astype(int)
    cols = [1, 2, 3, 4]
    score = t.pivot(index="OverTime", columns="WorkLifeBalance",
                    values="EngagementIndex").reindex(index=["No", "Yes"], columns=cols)
    count = t.pivot(index="OverTime", columns="WorkLifeBalance",
                    values="Employees").reindex(index=["No", "Yes"], columns=cols)
    text = [[("" if pd.isna(score.iloc[i, j]) else
              f"{score.iloc[i, j]:.1f}<br>(n={int(count.iloc[i, j])})")
             for j in range(len(cols))] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=score.values, x=[str(c) for c in cols], y=["No overtime", "Overtime"],
        text=text, texttemplate="%{text}", colorscale="Blues", showscale=False,
        xgap=3, ygap=3,
        hovertemplate="%{y}<br>Work-life balance %{x}<br>Avg engagement: %{z:.1f}<extra></extra>"))
    fig.update_layout(title="Avg engagement: Overtime x Work-Life Balance (n = employees)")
    fig.update_xaxes(title="Work-life balance rating (1 = poor, 4 = excellent)")
    return _tidy(fig, 300, grid="none")
