"""
variance_tracker.py

Compares the live rolling forecast against an implied "original budget" and
backtests the forecasting model's historical accuracy.

Since most companies don't have a machine-readable copy of the budget that
was locked at the start of the year, load_original_budget() reconstructs a
plausible one from the actuals using a fixed growth assumption. Everything
downstream (variance, drivers, accuracy) treats that as the baseline plan.
"""

import numpy as np
import pandas as pd

from forecast_engine import MONTH_ORDER, ALL_METRICS, DRIVER_METRICS, generate_forecast

# Fixed growth assumptions used to reconstruct the implied original budget.
BUDGET_REVENUE_GROWTH = 0.05  # +5% revenue growth, budgeted for the full year
BUDGET_COST_GROWTH = 0.04     # +4% cost growth, budgeted for the full year


def load_original_budget(actuals_df):
    """
    Generates an implied 12-month budget by anchoring to the first actual
    month and ramping revenue +5% / costs +4% linearly across the fiscal
    year. This simulates what the original budget looked like before any
    actuals came in.

    Returns:
        12-month budget dataframe with the same columns as actuals_df.
    """
    base_row = actuals_df.iloc[0]
    base_revenue = float(base_row["Revenue"])
    base_cogs = float(base_row["COGS"])
    base_sm = float(base_row["SalesMarketing"])
    base_rd = float(base_row["RD"])
    base_ga = float(base_row["GA"])

    rows = []
    n_months = len(MONTH_ORDER)
    for i, month in enumerate(MONTH_ORDER):
        # Linear ramp from the base month (i=0) up to base * (1 + rate) by
        # the final month (i=n_months-1).
        revenue_factor = 1 + BUDGET_REVENUE_GROWTH * (i / (n_months - 1))
        cost_factor = 1 + BUDGET_COST_GROWTH * (i / (n_months - 1))

        revenue = base_revenue * revenue_factor
        cogs = base_cogs * cost_factor
        sm = base_sm * cost_factor
        rd = base_rd * cost_factor
        ga = base_ga * cost_factor

        gross_profit = revenue - cogs
        total_opex = sm + rd + ga
        ebitda = gross_profit - total_opex

        rows.append({
            "Month": month,
            "Period_Type": "Budget",
            "Revenue": round(revenue),
            "COGS": round(cogs),
            "Gross_Profit": round(gross_profit),
            "SalesMarketing": round(sm),
            "RD": round(rd),
            "GA": round(ga),
            "Total_OpEx": round(total_opex),
            "EBITDA": round(ebitda),
        })

    return pd.DataFrame(rows, columns=list(actuals_df.columns))


def calculate_forecast_vs_budget(forecast_combined_df, budget_df):
    """
    Computes variance between the current rolling forecast (actuals +
    forecast) and the original budget, for every month and metric.

    Returns:
        Long-format variance dataframe with one row per (Month, Metric):
        Month, Metric, Forecast_Value, Budget_Value, Dollar_Variance,
        Percent_Variance.
    """
    merged = forecast_combined_df.merge(
        budget_df, on="Month", suffixes=("_forecast", "_budget")
    )

    records = []
    for _, row in merged.iterrows():
        for metric in ALL_METRICS:
            forecast_val = float(row[f"{metric}_forecast"])
            budget_val = float(row[f"{metric}_budget"])
            dollar_variance = forecast_val - budget_val
            percent_variance = (dollar_variance / budget_val * 100) if budget_val != 0 else 0.0

            records.append({
                "Month": row["Month"],
                "Metric": metric,
                "Forecast_Value": forecast_val,
                "Budget_Value": budget_val,
                "Dollar_Variance": dollar_variance,
                "Percent_Variance": percent_variance,
            })

    variance_df = pd.DataFrame(records)
    variance_df["Month"] = pd.Categorical(variance_df["Month"], categories=MONTH_ORDER, ordered=True)
    variance_df = variance_df.sort_values(["Month", "Metric"]).reset_index(drop=True)
    variance_df["Month"] = variance_df["Month"].astype(str)
    return variance_df


def get_reforecast_drivers(variance_df):
    """
    Identifies which metrics have moved the most vs. budget across the full
    year, ranked by absolute cumulative dollar variance.

    Returns:
        Dataframe of the top 5 drivers: Metric, Cumulative_Dollar_Variance,
        Cumulative_Percent_Variance, Direction (Favorable/Unfavorable).
    """
    grouped = variance_df.groupby("Metric").agg(
        Cumulative_Forecast=("Forecast_Value", "sum"),
        Cumulative_Budget=("Budget_Value", "sum"),
        Cumulative_Dollar_Variance=("Dollar_Variance", "sum"),
    ).reset_index()

    grouped["Cumulative_Percent_Variance"] = grouped.apply(
        lambda r: (r["Cumulative_Dollar_Variance"] / r["Cumulative_Budget"] * 100)
        if r["Cumulative_Budget"] != 0 else 0.0,
        axis=1,
    )

    # For cost lines, a positive dollar variance (spending more than
    # budgeted) is unfavorable; for revenue/profit lines it's favorable.
    cost_metrics = {"COGS", "SalesMarketing", "RD", "GA", "Total_OpEx"}

    def direction(row):
        is_cost = row["Metric"] in cost_metrics
        favorable = (row["Cumulative_Dollar_Variance"] < 0) if is_cost else (row["Cumulative_Dollar_Variance"] > 0)
        return "Favorable" if favorable else "Unfavorable"

    grouped["Direction"] = grouped.apply(direction, axis=1)
    grouped["Abs_Variance"] = grouped["Cumulative_Dollar_Variance"].abs()

    top5 = grouped.sort_values("Abs_Variance", ascending=False).head(5).drop(columns=["Abs_Variance"])
    return top5.reset_index(drop=True)


def calculate_forecast_accuracy(actuals_df, method="trend"):
    """
    Backtests the forecasting model: trains on the first 3 months of
    actuals, "forecasts" months 4-6, then compares those predictions to
    what actually happened.

    Returns:
        dict with mape_revenue, mape_ebitda, and comparison_df (Month,
        Actual_Revenue, Predicted_Revenue, Actual_EBITDA, Predicted_EBITDA)
    """
    if len(actuals_df) < 6:
        return {
            "mape_revenue": None,
            "mape_ebitda": None,
            "comparison_df": pd.DataFrame(
                columns=["Month", "Actual_Revenue", "Predicted_Revenue", "Actual_EBITDA", "Predicted_EBITDA"]
            ),
        }

    train = actuals_df.iloc[:3].reset_index(drop=True)
    holdout = actuals_df.iloc[3:6].reset_index(drop=True)
    holdout_months = holdout["Month"].tolist()

    predicted = generate_forecast(train, holdout_months, method=method)

    comparison_df = pd.DataFrame({
        "Month": holdout_months,
        "Actual_Revenue": holdout["Revenue"].astype(float).values,
        "Predicted_Revenue": predicted["Revenue"].astype(float).values,
        "Actual_EBITDA": holdout["EBITDA"].astype(float).values,
        "Predicted_EBITDA": predicted["EBITDA"].astype(float).values,
    })

    def mape(actual, predicted_vals):
        actual = np.array(actual, dtype=float)
        predicted_vals = np.array(predicted_vals, dtype=float)
        mask = actual != 0
        if not mask.any():
            return 0.0
        return float(np.mean(np.abs((actual[mask] - predicted_vals[mask]) / actual[mask])) * 100)

    mape_revenue = mape(comparison_df["Actual_Revenue"], comparison_df["Predicted_Revenue"])
    mape_ebitda = mape(comparison_df["Actual_EBITDA"], comparison_df["Predicted_EBITDA"])

    return {
        "mape_revenue": mape_revenue,
        "mape_ebitda": mape_ebitda,
        "comparison_df": comparison_df,
    }
