# Rolling Forecast Engine

Automatically generates a rolling forecast for the remainder of the fiscal year using actual results, tracks variance against the original budget, and enables real-time what-if scenario analysis — replacing the manual monthly reforecast process with a dynamic, driver-based planning tool.

## What It Does
- Detects how many months of actuals exist and automatically forecasts the remainder of the year
- Offers three forecasting methods: linear regression trend, trailing 3-month average, and growth rate projection
- Tracks how the rolling forecast has moved vs the original budget and identifies the top drivers of change
- Backtests forecast accuracy using historical actuals to validate model reliability
- Enables real-time what-if analysis with revenue, cost, and one-time item toggles
- Exports full year P&L, variance analysis, and scenario outputs as CSV

## Results at a Glance

![Rolling forecast](assets/rolling_forecast.svg)

- Six months of actuals roll into a six-month trend projection, giving a full-year revenue estimate of **$5.78M**
- The forecast re-runs each month as new actuals land, so the full-year view stays current

## Why It Matters
Most companies update their forecast by manually adjusting a spreadsheet every month. This tool takes actual results, identifies the underlying trend automatically, and projects the rest of the year in real time. Instead of spending a week rebuilding the forecast, an FP&A analyst spends 10 minutes reviewing and adjusting assumptions. That is the difference between reactive reporting and proactive financial planning.

## Tech Stack
Python • Streamlit • Pandas • NumPy • Scikit-Learn • Plotly

## How to Run
git clone https://github.com/mmaxtaylor2/rolling-forecast-engine
cd rolling-forecast-engine
pip install -r requirements.txt
streamlit run app.py

## Key Features
- Three forecast methods selectable in real time
- Actuals vs forecast clearly distinguished throughout
- Forecast accuracy backtesting using holdout validation
- What-if scenario toggles updating full year EBITDA live
- Reforecast driver analysis showing what moved vs original budget

## Skills
FP&A • Rolling Forecast • Driver-Based Planning • Variance Analysis • Linear Regression • Python • Streamlit • Pandas • NumPy • Scikit-Learn • Plotly • Workflow Automation
