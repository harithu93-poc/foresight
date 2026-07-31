"""
Trend Forecasting agent.

Two signals, deliberately kept separate because they answer different
questions:

1. Annual model (Holt's linear trend) — long-run trajectory, using ~10
   years of 10-K data. Slow to react: it only saw the FY2022 decline
   after the fact, because every prior annual point had been growth.

2. Quarterly YoY deceleration — compares each quarter to the SAME quarter
   a year earlier (removes seasonality), then checks how much that growth
   rate is slowing quarter over quarter. This is the leading indicator:
   backtesting showed it would have flagged Stitch Fix's real decline
   about two quarters before the annual figure confirmed it.
"""

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from src.utils import records_to_df, to_native

MIN_ANNUAL_POINTS = 4          # Holt's method needs at least this many to fit a trend
DECELERATION_THRESHOLD_PTS = 8.0  # flag if YoY growth rate drops this many points, Q over Q


def annual_series(df: pd.DataFrame) -> pd.Series:
    """Reduce the mixed quarterly/annual revenue frame down to just the
    clean annual (10-K, ~365 day duration) points, indexed by fiscal year."""
    annual = df[df["duration_days"].between(350, 380)].sort_values("end_date")
    return annual.set_index(annual["end_date"].dt.year)["value"]


def quarterly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Just the clean single-quarter (~90 day) rows, chronologically sorted —
    used by the backtest to step through history one quarter at a time."""
    return df[df["duration_days"].between(80, 100)].sort_values("end_date").reset_index(drop=True)


def quarterly_yoy_growth(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce to clean single-quarter (~90 day) points, then compute growth
    vs the same fiscal_period label one year prior — grouping by fp handles
    this robustly even with gaps, rather than assuming a fixed row offset."""
    q = df[df["duration_days"].between(80, 100)].sort_values("end_date").copy()
    q = q.sort_values(["fiscal_period", "end_date"])
    q["yoy_growth_pct"] = q.groupby("fiscal_period")["value"].pct_change() * 100
    return q.sort_values("end_date").reset_index(drop=True)


def quarterly_trend_history(df: pd.DataFrame, lookback: int = 6) -> dict:
    """Richer evidence than a single deceleration point: the recent
    trajectory and how many consecutive quarters have shown growth. This is
    what actually lets a reasoning agent argue 'three quarters running'
    rather than just citing one number."""
    q = quarterly_yoy_growth(df).dropna(subset=["yoy_growth_pct"]).tail(lookback)

    consecutive_positive = 0
    for growth in reversed(q["yoy_growth_pct"].tolist()):
        if growth > 0:
            consecutive_positive += 1
        else:
            break

    return {
        "recent_quarters": [
            {"end_date": str(row["end_date"].date()), "yoy_growth_pct": round(row["yoy_growth_pct"], 1)}
            for _, row in q.iterrows()
        ],
        "consecutive_positive_quarters": consecutive_positive,
    }


def quarterly_decline_signal(df: pd.DataFrame) -> dict:
    """The leading-indicator check: is growth decelerating fast, or has it
    already gone negative?"""
    q = quarterly_yoy_growth(df).dropna(subset=["yoy_growth_pct"])

    if len(q) < 2:
        return {"quarterly_decline_risk": None, "latest_yoy_growth_pct": None,
                "yoy_deceleration_pts": None, "latest_quarter_end": None}

    latest, prior = q.iloc[-1], q.iloc[-2]
    deceleration = prior["yoy_growth_pct"] - latest["yoy_growth_pct"]  # positive = slowing down
    risk = bool(latest["yoy_growth_pct"] < 0 or deceleration >= DECELERATION_THRESHOLD_PTS)

    return {
        "quarterly_decline_risk": risk,
        "latest_yoy_growth_pct": round(latest["yoy_growth_pct"], 1),
        "yoy_deceleration_pts": round(deceleration, 1),
        "latest_quarter_end": str(latest["end_date"].date()),
    }


def trend_forecasting_agent(state: dict) -> dict:
    df = records_to_df(state["raw_financials"])
    series = annual_series(df)
    quarterly = quarterly_decline_signal(df)

    print(f"[trend_forecasting] Quarterly signal: YoY {quarterly['latest_yoy_growth_pct']}%, "
          f"deceleration {quarterly['yoy_deceleration_pts']}pts, "
          f"risk={quarterly['quarterly_decline_risk']}")

    if len(series) < MIN_ANNUAL_POINTS:
        print(f"[trend_forecasting] Only {len(series)} annual points — too few to fit a trend")
        return to_native({"trend_signals": None, "revenue_decline_risk": None, "forecast_growth_pct": None,
                           "quarterly_trend_history": quarterly_trend_history(df), **quarterly})

    model = ExponentialSmoothing(series, trend="add", damped_trend=True).fit()
    forecast = model.forecast(2)

    latest_actual = series.iloc[-1]
    next_year_forecast = forecast.iloc[0]
    forecast_growth_pct = round((next_year_forecast - latest_actual) / latest_actual * 100, 1)

    print(f"[trend_forecasting] Annual model: latest {latest_actual:,.0f} -> "
          f"forecast next year: {next_year_forecast:,.0f} ({forecast_growth_pct:+.1f}%)")

    return to_native({
        "trend_signals": {
            "history": series.round(0).to_dict(),
            "forecast": forecast.round(0).to_dict(),
        },
        "revenue_decline_risk": bool(forecast_growth_pct < 0),
        "forecast_growth_pct": forecast_growth_pct,
        "quarterly_trend_history": quarterly_trend_history(df),
        **quarterly,
    })
