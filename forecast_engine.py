"""
forecast_engine.py

Core forecasting logic for the Rolling Forecast Engine.

Given a set of monthly actuals, this module:
  1. Splits actuals from the remaining (blank) forecast periods
  2. Calculates trend statistics per P&L line item
  3. Projects the remainder of the fiscal year using one of three methods
  4. Combines actuals + forecast into a single 12-month view
  5. Rolls the combined view up into full-year estimates
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Canonical fiscal year month order. All dataframes in this app are sorted
# against this list rather than relying on the CSV's row order.
MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# The core cost/revenue lines that are independently projected. Everything
# else (Gross_Profit, Total_OpEx, EBITDA) is derived arithmetically from
# these so the P&L always ties out.
DRIVER_METRICS = ["Revenue", "COGS", "SalesMarketing", "RD", "GA"]

# All numeric P&L columns, driver + derived.
ALL_METRICS = ["Revenue", "COGS", "Gross_Profit", "SalesMarketing", "RD", "GA", "Total_OpEx", "EBITDA"]


def split_actuals_forecast(df):
    """
    Splits a combined P&L dataframe into actuals and forecast periods
    based on the Period_Type column.

    Returns:
        (actuals_df, forecast_df) — both sorted into fiscal-year month order
        and with their index reset.
    """
    df = df.copy()
    df["Month"] = pd.Categorical(df["Month"], categories=MONTH_ORDER, ordered=True)
    df = df.sort_values("Month")

    actuals_df = df[df["Period_Type"] == "Actual"].reset_index(drop=True)
    forecast_df = df[df["Period_Type"] == "Forecast"].reset_index(drop=True)

    actuals_df["Month"] = actuals_df["Month"].astype(str)
    forecast_df["Month"] = forecast_df["Month"].astype(str)

    return actuals_df, forecast_df


def calculate_trends(actuals_df):
    """
    Calculates trend statistics for each numeric metric in actuals_df.

    For each metric, computes:
      - avg_monthly_value: simple mean across all actual months
      - avg_mom_growth_rate: mean of month-over-month % change
      - linear_slope / linear_intercept: sklearn LinearRegression fit
        against month index (0, 1, 2, ...)
      - coefficient_of_variation: std / mean, a measure of volatility

    Returns:
        dict keyed by metric name -> dict of stats
    """
    trends = {}
    n = len(actuals_df)

    for metric in ALL_METRICS:
        values = actuals_df[metric].astype(float).values

        avg_monthly_value = float(np.mean(values))

        # Month-over-month growth rate, ignoring the undefined first delta
        # and guarding against division by zero on a zero-value month.
        mom_growth_rates = []
        for i in range(1, n):
            prev, curr = values[i - 1], values[i]
            if prev != 0:
                mom_growth_rates.append((curr - prev) / prev)
        avg_mom_growth_rate = float(np.mean(mom_growth_rates)) if mom_growth_rates else 0.0

        # Linear regression of value vs. time index.
        X = np.arange(n).reshape(-1, 1)
        y = values
        model = LinearRegression()
        model.fit(X, y)
        linear_slope = float(model.coef_[0])
        linear_intercept = float(model.intercept_)

        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1) if n > 1 else 0.0
        coefficient_of_variation = float(std_val / mean_val) if mean_val != 0 else 0.0

        trends[metric] = {
            "avg_monthly_value": avg_monthly_value,
            "avg_mom_growth_rate": avg_mom_growth_rate,
            "linear_slope": linear_slope,
            "linear_intercept": linear_intercept,
            "coefficient_of_variation": coefficient_of_variation,
        }

    return trends


def _project_trend(history, n_future):
    """Linear regression projection, continuing the time index forward."""
    n = len(history)
    X = np.arange(n).reshape(-1, 1)
    y = np.array(history, dtype=float)
    model = LinearRegression()
    model.fit(X, y)

    future_X = np.arange(n, n + n_future).reshape(-1, 1)
    preds = model.predict(future_X)
    return [max(0.0, float(p)) for p in preds]


def _project_average(history, n_future):
    """
    Recursive trailing 3-month average: each new forecast month is the
    average of the last 3 known values (actual or already-forecasted),
    so the average adapts as it walks forward through the year.
    """
    running = list(history)
    preds = []
    for _ in range(n_future):
        trailing = running[-3:] if len(running) >= 3 else running
        next_val = max(0.0, float(np.mean(trailing)))
        preds.append(next_val)
        running.append(next_val)
    return preds


def _project_growth(history, n_future):
    """Compounds the average historical month-over-month growth rate forward."""
    deltas = []
    for i in range(1, len(history)):
        prev, curr = history[i - 1], history[i]
        if prev != 0:
            deltas.append((curr - prev) / prev)
    growth_rate = float(np.mean(deltas)) if deltas else 0.0

    preds = []
    last_val = history[-1]
    for _ in range(n_future):
        last_val = max(0.0, last_val * (1 + growth_rate))
        preds.append(last_val)
    return preds


def generate_forecast(actuals_df, forecast_periods, method="trend"):
    """
    Generates forecast values for the remaining months of the fiscal year.

    Args:
        actuals_df: dataframe of actual months (from split_actuals_forecast)
        forecast_periods: list of month names to forecast, OR a dataframe
            with a Month column (e.g. the forecast_df from split_actuals_forecast)
        method: 'trend' | 'average' | 'growth'

    Returns:
        forecast_df with the same columns as actuals_df, Period_Type set to
        'Forecast', and Gross_Profit / Total_OpEx / EBITDA always derived
        arithmetically from the projected driver metrics.
    """
    if isinstance(forecast_periods, pd.DataFrame):
        months = forecast_periods["Month"].tolist()
    else:
        months = list(forecast_periods)

    n_future = len(months)
    if n_future == 0:
        return pd.DataFrame(columns=actuals_df.columns)

    projector = {
        "trend": _project_trend,
        "average": _project_average,
        "growth": _project_growth,
    }.get(method, _project_trend)

    projected = {}
    for metric in DRIVER_METRICS:
        history = actuals_df[metric].astype(float).tolist()
        projected[metric] = projector(history, n_future)

    rows = []
    for i, month in enumerate(months):
        revenue = projected["Revenue"][i]
        cogs = projected["COGS"][i]
        sm = projected["SalesMarketing"][i]
        rd = projected["RD"][i]
        ga = projected["GA"][i]

        gross_profit = revenue - cogs
        total_opex = sm + rd + ga
        ebitda = gross_profit - total_opex

        rows.append({
            "Month": month,
            "Period_Type": "Forecast",
            "Revenue": round(revenue),
            "COGS": round(cogs),
            "Gross_Profit": round(gross_profit),
            "SalesMarketing": round(sm),
            "RD": round(rd),
            "GA": round(ga),
            "Total_OpEx": round(total_opex),
            "EBITDA": round(ebitda),
        })

    forecast_df = pd.DataFrame(rows, columns=actuals_df.columns)
    return forecast_df


def combine_actuals_forecast(actuals_df, forecast_df):
    """
    Combines actuals and forecast into a single 12-month dataframe, sorted
    into fiscal-year order, with Period_Type marking each row's origin.
    """
    combined = pd.concat([actuals_df, forecast_df], ignore_index=True)
    combined["Month"] = pd.Categorical(combined["Month"], categories=MONTH_ORDER, ordered=True)
    combined = combined.sort_values("Month").reset_index(drop=True)
    combined["Month"] = combined["Month"].astype(str)
    return combined


def calculate_full_year_estimates(combined_df):
    """
    Rolls the combined 12-month P&L up into headline full-year estimates.

    Returns:
        dict with full_year_revenue, full_year_ebitda, ebitda_margin,
        h1_revenue, h2_revenue, h1_pct, h2_pct, best_month, worst_month
    """
    full_year_revenue = float(combined_df["Revenue"].sum())
    full_year_ebitda = float(combined_df["EBITDA"].sum())
    ebitda_margin = (full_year_ebitda / full_year_revenue) if full_year_revenue else 0.0

    h1_months = MONTH_ORDER[:6]
    h2_months = MONTH_ORDER[6:]
    h1_revenue = float(combined_df[combined_df["Month"].isin(h1_months)]["Revenue"].sum())
    h2_revenue = float(combined_df[combined_df["Month"].isin(h2_months)]["Revenue"].sum())
    h1_pct = (h1_revenue / full_year_revenue) if full_year_revenue else 0.0
    h2_pct = (h2_revenue / full_year_revenue) if full_year_revenue else 0.0

    best_row = combined_df.loc[combined_df["EBITDA"].idxmax()]
    worst_row = combined_df.loc[combined_df["EBITDA"].idxmin()]

    return {
        "full_year_revenue": full_year_revenue,
        "full_year_ebitda": full_year_ebitda,
        "ebitda_margin": ebitda_margin,
        "h1_revenue": h1_revenue,
        "h2_revenue": h2_revenue,
        "h1_pct": h1_pct,
        "h2_pct": h2_pct,
        "best_month": {"month": best_row["Month"], "ebitda": float(best_row["EBITDA"])},
        "worst_month": {"month": worst_row["Month"], "ebitda": float(worst_row["EBITDA"])},
    }
