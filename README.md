# Rolling Forecast Engine

**Skills:** Python (pandas, NumPy, scikit-learn, Plotly) · Streamlit · rolling forecasts · variance analysis · backtesting

**Keywords:** Rolling forecast · Reforecasting · Budget vs. forecast · Forecast accuracy · Financial planning

Each month a new set of actuals comes in and the rest of the year has to be reforecast. This app detects how many months of actuals exist, forecasts the remaining months, and compares the new full-year view to the original budget.

![Rolling forecast](assets/rolling_forecast.svg)

**What I found** (sample data)
- **Six months of actuals plus a six-month trend projection give full-year revenue of about $5.78M**
- Revenue in the actuals grows about $6K a month on a straight-line trend, which is what the projection carries forward
- The forecast reruns as each new month of actuals lands, so the full-year number stays current

**What it does:** three forecast methods (linear trend, trailing 3-month average, growth rate), a reforecast-vs-budget driver table, backtesting on past actuals, what-if toggles for revenue, costs and one-time items, and CSV export.

**Run it:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pipeline

```mermaid
flowchart LR
    S0["Actuals CSV"]
    S1["Split actuals<br/>and open months"]
    S2["Forecast<br/>3 methods"]
    S3["Full-year view<br/>vs. budget"]
    S4["Backtest and<br/>what-if"]
    S0 --> S1 --> S2 --> S3 --> S4
```
