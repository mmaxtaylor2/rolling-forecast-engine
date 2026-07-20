"""
app.py

Rolling Forecast Engine — a Streamlit app that takes monthly actuals,
automatically forecasts the remainder of the fiscal year, tracks variance
against an implied original budget, and lets an FP&A analyst stress-test
assumptions in real time.
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecast_engine import (
    ALL_METRICS,
    MONTH_ORDER,
    calculate_full_year_estimates,
    calculate_trends,
    combine_actuals_forecast,
    generate_forecast,
    split_actuals_forecast,
)
from variance_tracker import (
    calculate_forecast_accuracy,
    calculate_forecast_vs_budget,
    get_reforecast_drivers,
    load_original_budget,
)

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Rolling Forecast Engine", layout="wide", page_icon="🔄")

ACTUAL_COLOR = "#1f4e8c"      # solid blue — actuals
FORECAST_COLOR = "#1f4e8c"    # same hue, dashed — forecast
BUDGET_COLOR = "#8c8c8c"      # gray — original budget
POSITIVE_COLOR = "#0a7d2c"
NEGATIVE_COLOR = "#c0392b"
FORECAST_SHADE = "rgba(31, 78, 140, 0.12)"

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------

def apply_adjustments(forecast_df, revenue_adj_pct, cost_adj_pct, one_time_item=0.0):
    """
    Applies a revenue growth adjustment and a cost efficiency adjustment on
    top of a base forecast, then re-derives Gross_Profit / Total_OpEx /
    EBITDA so the P&L continues to tie out. An optional one-time item is
    added directly to the final forecast month's EBITDA (and Total_OpEx, as
    a contra-expense) so it flows into full-year EBITDA exactly once.
    """
    df = forecast_df.copy()
    if df.empty:
        return df

    df["Revenue"] = df["Revenue"].astype(float) * (1 + revenue_adj_pct / 100)
    for col in ["COGS", "SalesMarketing", "RD", "GA"]:
        df[col] = df[col].astype(float) * (1 + cost_adj_pct / 100)

    df["Gross_Profit"] = df["Revenue"] - df["COGS"]
    df["Total_OpEx"] = df["SalesMarketing"] + df["RD"] + df["GA"]
    df["EBITDA"] = df["Gross_Profit"] - df["Total_OpEx"]

    if one_time_item:
        # Apply the one-time item entirely in the last forecast month so it
        # reads clearly as a discrete event rather than being smeared
        # across every remaining month.
        last_idx = df.index[-1]
        df.loc[last_idx, "EBITDA"] += one_time_item

    for col in ["Revenue", "COGS", "Gross_Profit", "SalesMarketing", "RD", "GA", "Total_OpEx", "EBITDA"]:
        df[col] = df[col].round().astype(int)

    return df


def render_actual_forecast_chart(combined_df, metric, cv, show_confidence, title):
    """Builds a Plotly line chart with a solid actual line, dashed forecast
    line, a dotted boundary marker, and an optional shaded confidence band."""
    actual_rows = combined_df[combined_df["Period_Type"] == "Actual"]
    forecast_rows = combined_df[combined_df["Period_Type"] == "Forecast"]

    fig = go.Figure()

    # Actual line — solid.
    fig.add_trace(go.Scatter(
        x=actual_rows["Month"], y=actual_rows[metric],
        mode="lines+markers", name="Actual",
        line=dict(color=ACTUAL_COLOR, width=3),
        marker=dict(size=7),
    ))

    if not forecast_rows.empty:
        # Connect the forecast line to the last actual point for visual
        # continuity, and dash it to distinguish it from actuals.
        connector_x = [actual_rows["Month"].iloc[-1]] + forecast_rows["Month"].tolist() if not actual_rows.empty else forecast_rows["Month"].tolist()
        connector_y = [actual_rows[metric].iloc[-1]] + forecast_rows[metric].tolist() if not actual_rows.empty else forecast_rows[metric].tolist()

        fig.add_trace(go.Scatter(
            x=connector_x, y=connector_y,
            mode="lines+markers", name="Forecast",
            line=dict(color=FORECAST_COLOR, width=3, dash="dash"),
            marker=dict(size=7),
        ))

        if show_confidence:
            upper = [v * (1 + cv) for v in connector_y]
            lower = [max(0, v * (1 - cv)) for v in connector_y]
            fig.add_trace(go.Scatter(
                x=connector_x + connector_x[::-1],
                y=upper + lower[::-1],
                fill="toself", fillcolor=FORECAST_SHADE,
                line=dict(color="rgba(0,0,0,0)"),
                name="Confidence Range", showlegend=True,
                hoverinfo="skip",
            ))

        # Dotted boundary line + label at the first forecast month.
        boundary_x = forecast_rows["Month"].iloc[0]
        fig.add_shape(
            type="line", xref="x", yref="paper",
            x0=boundary_x, x1=boundary_x, y0=0, y1=1,
            line=dict(color="gray", width=1.5, dash="dot"),
        )
        fig.add_annotation(
            x=boundary_x, y=1.06, xref="x", yref="paper",
            text="Forecast begins", showarrow=False,
            font=dict(size=11, color="gray"),
        )

    fig.update_layout(
        title=title,
        xaxis=dict(categoryorder="array", categoryarray=MONTH_ORDER),
        yaxis=dict(title="$", tickformat="$,.0f"),
        height=380,
        margin=dict(t=60, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.1, xanchor="right", x=1),
    )
    return fig


def style_pnl_table(pnl_table, period_type_map):
    """Applies background shading for actual vs forecast columns and
    green/red font color to the EBITDA row."""
    def styler(df):
        styles = pd.DataFrame("", index=df.index, columns=df.columns)
        for col in df.columns:
            if col == "Annual Total":
                styles[col] = "background-color:#eef2f7; font-weight:bold;"
            elif period_type_map.get(col) == "Forecast":
                styles[col] = "background-color:#f2f2f2;"
            else:
                styles[col] = "background-color:#ffffff;"
        for col in df.columns:
            val = df.loc["EBITDA", col]
            color = POSITIVE_COLOR if val >= 0 else NEGATIVE_COLOR
            styles.loc["EBITDA", col] += f"color:{color}; font-weight:bold;"
        return styles

    return pnl_table.style.apply(styler, axis=None).format("${:,.0f}")


def fmt_dollars(x):
    return f"${x:,.0f}"


def fmt_pct(x):
    return f"{x:+.1f}%"


# ----------------------------------------------------------------------------
# Section 1 — Header
# ----------------------------------------------------------------------------
st.title("Rolling Forecast Engine")
st.markdown(
    "Upload actuals to automatically generate a rolling forecast for the remainder of the year, "
    "track variance vs original budget, and update assumptions in real time"
)
st.divider()

# ----------------------------------------------------------------------------
# Section 2 — Data Input
# ----------------------------------------------------------------------------
st.subheader("Data Input")

col_upload, col_sample = st.columns([3, 1])
with col_upload:
    uploaded_file = st.file_uploader("Upload actuals CSV", type=["csv"])
with col_sample:
    st.write("")
    load_sample_clicked = st.button("Load Sample Data", width="stretch")

if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

if uploaded_file is not None:
    st.session_state.raw_df = pd.read_csv(uploaded_file)

if load_sample_clicked:
    # Locate sample_data/actuals.csv relative to this script, so the app
    # works regardless of the working directory it's launched from.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sample_path = os.path.join(script_dir, "sample_data", "actuals.csv")
    st.session_state.raw_df = pd.read_csv(sample_path)

if st.session_state.raw_df is None:
    st.info("Upload an actuals CSV or click **Load Sample Data** to get started.")
    st.stop()

raw_df = st.session_state.raw_df
actuals_df, forecast_template_df = split_actuals_forecast(raw_df)

n_actual_months = len(actuals_df)
n_forecast_months = len(forecast_template_df)

info_col1, info_col2 = st.columns(2)
with info_col1:
    st.metric("Months of Actuals Detected", n_actual_months)
with info_col2:
    st.metric("Forecast Months Remaining", n_forecast_months)

with st.expander("Preview Actuals Data"):
    st.dataframe(actuals_df, width="stretch")

if n_actual_months < 2:
    st.warning("At least 2 months of actuals are needed to generate a trend-based forecast.")
    st.stop()

st.divider()

# ----------------------------------------------------------------------------
# Section 3 — Forecast Method Selection (sidebar)
# ----------------------------------------------------------------------------
st.sidebar.header("Forecast Assumptions")

method_label = st.sidebar.radio(
    "Forecast Method",
    ["Trend (Linear Regression)", "Trailing 3-Month Average", "Growth Rate"],
)
method_map = {
    "Trend (Linear Regression)": "trend",
    "Trailing 3-Month Average": "average",
    "Growth Rate": "growth",
}
forecast_method = method_map[method_label]

revenue_adj_pct = st.sidebar.slider("Revenue Growth Adjustment %", -20, 20, 0)
cost_adj_pct = st.sidebar.slider("Cost Efficiency Adjustment %", -20, 20, 0)
show_confidence = st.sidebar.checkbox("Show Forecast Confidence Range")

# ----------------------------------------------------------------------------
# Core forecast pipeline — reruns live on every sidebar change.
# ----------------------------------------------------------------------------
trends = calculate_trends(actuals_df)
base_forecast_df = generate_forecast(actuals_df, forecast_template_df, method=forecast_method)
forecast_df = apply_adjustments(base_forecast_df, revenue_adj_pct, cost_adj_pct)
combined_df = combine_actuals_forecast(actuals_df, forecast_df)
estimates = calculate_full_year_estimates(combined_df)
accuracy = calculate_forecast_accuracy(actuals_df, method=forecast_method)

# ----------------------------------------------------------------------------
# Section 4 — Full Year Estimates KPI Strip
# ----------------------------------------------------------------------------
st.subheader("Full Year Estimates")

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Full Year Revenue", fmt_dollars(estimates["full_year_revenue"]))
kpi2.metric("Full Year EBITDA", fmt_dollars(estimates["full_year_ebitda"]))
kpi3.metric("EBITDA Margin", f"{estimates['ebitda_margin'] * 100:.1f}%")
kpi4.metric("H1 vs H2 Revenue Split", f"{estimates['h1_pct'] * 100:.0f}% / {estimates['h2_pct'] * 100:.0f}%")

if accuracy["mape_revenue"] is not None:
    avg_mape = (accuracy["mape_revenue"] + accuracy["mape_ebitda"]) / 2
    kpi5.metric("Forecast Model Accuracy (MAPE)", f"{avg_mape:.1f}%")
else:
    kpi5.metric("Forecast Model Accuracy (MAPE)", "N/A", help="Requires at least 6 months of actuals")

st.divider()

# ----------------------------------------------------------------------------
# Section 5 — Combined Actuals + Forecast Charts
# ----------------------------------------------------------------------------
st.subheader("Revenue & EBITDA — Actuals + Forecast")

revenue_cv = trends["Revenue"]["coefficient_of_variation"]
ebitda_cv = trends["EBITDA"]["coefficient_of_variation"]

st.plotly_chart(
    render_actual_forecast_chart(combined_df, "Revenue", revenue_cv, show_confidence, "Revenue"),
    width="stretch",
)
st.plotly_chart(
    render_actual_forecast_chart(combined_df, "EBITDA", ebitda_cv, show_confidence, "EBITDA"),
    width="stretch",
)

st.divider()

# ----------------------------------------------------------------------------
# Section 6 — Full Year P&L Table
# ----------------------------------------------------------------------------
st.subheader("Full Year P&L")

pnl_table = combined_df.set_index("Month")[ALL_METRICS].T
pnl_table = pnl_table[MONTH_ORDER]
pnl_table["Annual Total"] = pnl_table[MONTH_ORDER].sum(axis=1)

period_type_map = dict(zip(combined_df["Month"], combined_df["Period_Type"]))

st.dataframe(style_pnl_table(pnl_table, period_type_map), width="stretch")

pnl_csv = pnl_table.reset_index().rename(columns={"index": "Metric"}).to_csv(index=False)
st.download_button("Download Full Year P&L (CSV)", pnl_csv, file_name="full_year_pnl.csv", mime="text/csv")

st.divider()

# ----------------------------------------------------------------------------
# Section 7 — Forecast vs Budget Variance
# ----------------------------------------------------------------------------
st.subheader("Rolling Forecast vs Original Budget")
st.markdown(
    "Shows how the current forecast compares to where the budget expected us to be at year end"
)

budget_df = load_original_budget(actuals_df)
variance_df = calculate_forecast_vs_budget(combined_df, budget_df)
drivers_df = get_reforecast_drivers(variance_df)

rev_variance = variance_df[variance_df["Metric"] == "Revenue"]
ebitda_variance = variance_df[variance_df["Metric"] == "EBITDA"]

rev_dollar_var = rev_variance["Dollar_Variance"].sum()
rev_budget_total = rev_variance["Budget_Value"].sum()
rev_pct_var = (rev_dollar_var / rev_budget_total * 100) if rev_budget_total else 0.0

ebitda_dollar_var = ebitda_variance["Dollar_Variance"].sum()
ebitda_budget_total = ebitda_variance["Budget_Value"].sum()
ebitda_pct_var = (ebitda_dollar_var / ebitda_budget_total * 100) if ebitda_budget_total else 0.0

vb_col1, vb_col2 = st.columns(2)
vb_col1.metric("Full Year Revenue vs Budget", fmt_dollars(rev_dollar_var), fmt_pct(rev_pct_var))
vb_col2.metric("Full Year EBITDA vs Budget", fmt_dollars(ebitda_dollar_var), fmt_pct(ebitda_pct_var))

# Grouped bar chart: forecast vs budget, by month, for Revenue and EBITDA.
budget_chart = go.Figure()
budget_chart.add_trace(go.Bar(
    x=rev_variance["Month"], y=rev_variance["Forecast_Value"],
    name="Revenue — Forecast", marker_color=ACTUAL_COLOR,
))
budget_chart.add_trace(go.Bar(
    x=rev_variance["Month"], y=rev_variance["Budget_Value"],
    name="Revenue — Budget", marker_color=BUDGET_COLOR,
))
budget_chart.add_trace(go.Bar(
    x=ebitda_variance["Month"], y=ebitda_variance["Forecast_Value"],
    name="EBITDA — Forecast", marker_color="#2e9e5b",
))
budget_chart.add_trace(go.Bar(
    x=ebitda_variance["Month"], y=ebitda_variance["Budget_Value"],
    name="EBITDA — Budget", marker_color="#bdbdbd",
))
budget_chart.update_layout(
    barmode="group",
    xaxis=dict(categoryorder="array", categoryarray=MONTH_ORDER),
    yaxis=dict(title="$", tickformat="$,.0f"),
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
    title="Monthly Forecast vs Budget — Revenue & EBITDA",
)
st.plotly_chart(budget_chart, width="stretch")

st.markdown("**Reforecast Drivers** — top 5 metrics explaining the variance from budget")
drivers_display = drivers_df.copy()
drivers_display["Cumulative_Dollar_Variance"] = drivers_display["Cumulative_Dollar_Variance"].map(fmt_dollars)
drivers_display["Cumulative_Percent_Variance"] = drivers_display["Cumulative_Percent_Variance"].map(lambda x: f"{x:+.1f}%")
st.dataframe(
    drivers_display[["Metric", "Cumulative_Dollar_Variance", "Cumulative_Percent_Variance", "Direction"]],
    width="stretch", hide_index=True,
)

st.divider()

# ----------------------------------------------------------------------------
# Section 8 — What-If Scenario Toggle
# ----------------------------------------------------------------------------
st.subheader("What-If Analysis")

wi_col1, wi_col2, wi_col3 = st.columns(3)
with wi_col1:
    wi_revenue_pct = st.slider("Revenue Upside / Downside %", -20, 20, 0, key="wi_revenue")
with wi_col2:
    wi_cost_pct = st.slider("Cost Increase / Decrease %", -20, 20, 0, key="wi_cost")
with wi_col3:
    wi_one_time = st.slider("One-Time Item $", -500000, 500000, 0, step=10000, key="wi_one_time")

whatif_forecast_df = apply_adjustments(base_forecast_df, revenue_adj_pct + wi_revenue_pct, cost_adj_pct + wi_cost_pct, wi_one_time)
whatif_combined_df = combine_actuals_forecast(actuals_df, whatif_forecast_df)
whatif_estimates = calculate_full_year_estimates(whatif_combined_df)

ebitda_delta = whatif_estimates["full_year_ebitda"] - estimates["full_year_ebitda"]

wcol1, wcol2, wcol3 = st.columns(3)
wcol1.metric("Base Case Full Year EBITDA", fmt_dollars(estimates["full_year_ebitda"]))
wcol2.metric("What-If Full Year EBITDA", fmt_dollars(whatif_estimates["full_year_ebitda"]), fmt_dollars(ebitda_delta))
wcol3.metric("What-If EBITDA Margin", f"{whatif_estimates['ebitda_margin'] * 100:.1f}%")

scenario_table = pd.DataFrame({
    "Metric": ["Full Year Revenue", "Full Year EBITDA", "EBITDA Margin"],
    "Base Case": [
        fmt_dollars(estimates["full_year_revenue"]),
        fmt_dollars(estimates["full_year_ebitda"]),
        f"{estimates['ebitda_margin'] * 100:.1f}%",
    ],
    "What-If Scenario": [
        fmt_dollars(whatif_estimates["full_year_revenue"]),
        fmt_dollars(whatif_estimates["full_year_ebitda"]),
        f"{whatif_estimates['ebitda_margin'] * 100:.1f}%",
    ],
})
st.dataframe(scenario_table, width="stretch", hide_index=True)

st.divider()

# ----------------------------------------------------------------------------
# Section 9 — Forecast Accuracy Metrics
# ----------------------------------------------------------------------------
st.subheader("Model Accuracy")

if accuracy["mape_revenue"] is not None:
    acc_col1, acc_col2 = st.columns(2)
    acc_col1.metric("Revenue MAPE", f"{accuracy['mape_revenue']:.1f}%")
    acc_col2.metric("EBITDA MAPE", f"{accuracy['mape_ebitda']:.1f}%")

    comparison_display = accuracy["comparison_df"].copy()
    for col in ["Actual_Revenue", "Predicted_Revenue", "Actual_EBITDA", "Predicted_EBITDA"]:
        comparison_display[col] = comparison_display[col].map(fmt_dollars)
    st.dataframe(comparison_display, width="stretch", hide_index=True)
    st.caption("Note: Based on training data from first 3 months of actuals")
else:
    st.info("At least 6 months of actuals are required to backtest forecast accuracy.")

st.divider()

# ----------------------------------------------------------------------------
# Section 10 — Export
# ----------------------------------------------------------------------------
st.subheader("Export")

exp_col1, exp_col2, exp_col3 = st.columns(3)

with exp_col1:
    st.download_button(
        "Download Full Year P&L (CSV)",
        pnl_csv,
        file_name="full_year_pnl.csv",
        mime="text/csv",
        key="export_pnl",
    )

with exp_col2:
    variance_csv = variance_df.to_csv(index=False)
    st.download_button(
        "Download Forecast vs Budget Variance (CSV)",
        variance_csv,
        file_name="forecast_vs_budget_variance.csv",
        mime="text/csv",
        key="export_variance",
    )

with exp_col3:
    whatif_export = pd.DataFrame({
        "Metric": ["Full Year Revenue", "Full Year EBITDA", "EBITDA Margin",
                   "Revenue Adjustment %", "Cost Adjustment %", "One-Time Item $"],
        "Base Case": [
            estimates["full_year_revenue"], estimates["full_year_ebitda"],
            estimates["ebitda_margin"], 0, 0, 0,
        ],
        "What-If Scenario": [
            whatif_estimates["full_year_revenue"], whatif_estimates["full_year_ebitda"],
            whatif_estimates["ebitda_margin"], wi_revenue_pct, wi_cost_pct, wi_one_time,
        ],
    })
    st.download_button(
        "Download What-If Scenario (CSV)",
        whatif_export.to_csv(index=False),
        file_name="whatif_scenario.csv",
        mime="text/csv",
        key="export_whatif",
    )
