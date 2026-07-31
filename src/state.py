"""
Shared state for the Foresight graph.

Every agent node receives the full ForesightState and returns a dict of
*only the fields it changed*. LangGraph merges that dict back into state
before handing it to the next node. This is why agents don't need to know
about each other directly — they just contract with the state shape.
"""

from typing import TypedDict, Optional


class ForesightState(TypedDict, total=False):
    # --- input ---
    company_name: str          # e.g. "Stitch Fix"
    cik: str                   # SEC EDGAR Central Index Key, e.g. "1576942"

    # --- filled in by the Data Collection agent ---
    raw_financials: Optional[list]   # revenue time series as plain records (see src/utils.py) — a
                                      # DataFrame can't go directly in checkpointed state, it isn't serializable
    data_quality_ok: bool                    # gate: did we get usable data?

    # --- filled in by the Trend Forecasting agent ---
    trend_signals: Optional[dict]              # history + forecast, for charting/reporting
    revenue_decline_risk: Optional[bool]        # annual model's flag (slow, lagging)
    forecast_growth_pct: Optional[float]        # magnitude, for the roadmap agent's narrative
    quarterly_decline_risk: Optional[bool]      # leading-indicator flag (fast, some noise)
    latest_yoy_growth_pct: Optional[float]
    yoy_deceleration_pts: Optional[float]
    latest_quarter_end: Optional[str]
    quarterly_trend_history: Optional[dict]     # trajectory + streak, for the synthesis agent

    # --- filled in by the Insight Synthesis agent ---
    insight_summary: Optional[dict]             # {verdict, confidence, reasoning, roadmap_framing}

    # --- filled in by the Churn Prediction agent ---
    churn_risk_score: Optional[float]         # average predicted churn probability
    churn_model_auc: Optional[float]          # model quality — how much to trust the score
    churn_drivers: Optional[list]              # SHAP feature importances, sorted

    # --- filled in by the Human Review checkpoint ---
    human_approved: Optional[bool]

    # --- filled in by the Market Trend agent ---
    market_trend_context: Optional[dict]      # {market_context, gap_addressable, supporting_evidence, confidence}

    # --- filled in by the Roadmap Recommendation agent ---
    roadmap_recommendations: Optional[dict]   # {recommendations: [...], overall_summary}
