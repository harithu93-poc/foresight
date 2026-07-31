"""
Backtest: fit the trend model using ONLY data through a cutoff year, then
check whether it correctly predicted the direction of the following year —
a real one, not a hypothetical. This is the actual feasibility test for the
whole POC: not "does the model run," but "would it have been useful."
"""

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from src.agents.data_collection import data_collection_agent
from src.agents.trend_forecasting import annual_series, quarterly_series, quarterly_decline_signal
from src.utils import records_to_df

# Note: this calls data_collection_agent directly rather than running the
# full graph. The backtest only ever needed raw_financials — running the
# whole pipeline (including the LLM-calling agents and the human review
# interrupt added later) would be wasteful and would require an API key
# just to test arithmetic that doesn't use one.


def run_quarterly_backtest(company_name: str = "Stitch Fix"):
    """Walk through history one quarter at a time, using ONLY data that
    would have been available as of that date, and check when the
    deceleration signal would have first fired — compared to when the
    annual model would have caught the same decline."""
    state = data_collection_agent({"company_name": company_name})
    df = records_to_df(state["raw_financials"])

    quarters = quarterly_series(df)
    print("Quarterly decline signal, evaluated as of each quarter (point-in-time):\n")
    for cutoff in quarters["end_date"]:
        available = df[df["end_date"] <= cutoff]
        signal = quarterly_decline_signal(available)
        if signal["quarterly_decline_risk"] is None:
            continue
        flag = "<-- RISK FLAGGED" if signal["quarterly_decline_risk"] else ""
        print(f"As of {cutoff.date()}: YoY {signal['latest_yoy_growth_pct']:+.1f}%, "
              f"deceleration {signal['yoy_deceleration_pts']:+.1f}pts  {flag}")


def run_backtest(company_name: str = "Stitch Fix", cutoff_year: int = 2021):
    state = data_collection_agent({"company_name": company_name})
    series = annual_series(records_to_df(state["raw_financials"]))

    train = series[series.index <= cutoff_year]
    actual_row = series[series.index == cutoff_year + 1]

    if len(train) < 4 or actual_row.empty:
        print("Not enough data on either side of the cutoff to backtest.")
        return

    model = ExponentialSmoothing(train, trend="add", damped_trend=True).fit()
    predicted = model.forecast(1).iloc[0]
    actual = actual_row.iloc[0]
    last_known = train.iloc[-1]

    predicted_direction = "decline" if predicted < last_known else "growth"
    actual_direction = "decline" if actual < last_known else "growth"

    print(f"Trained on FY{train.index.min()}-FY{train.index.max()} only "
          f"(model never saw FY{cutoff_year + 1} or later)")
    print(f"Predicted FY{cutoff_year + 1}: {predicted:,.0f}  ({predicted_direction})")
    print(f"Actual FY{cutoff_year + 1}:    {actual:,.0f}  ({actual_direction})")
    print(f"Direction correct: {predicted_direction == actual_direction}")


if __name__ == "__main__":
    run_backtest()
    print()
    run_quarterly_backtest()
