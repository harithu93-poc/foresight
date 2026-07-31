"""
Foresight — interactive demo dashboard.

Runs the actual multi-agent pipeline live, including the real human review
checkpoint as genuine Approve/Reject buttons (not a terminal [y/n] prompt),
and displays every stage's output as it becomes available.

Run with: streamlit run dashboard.py
"""

import uuid
import streamlit as st
import plotly.graph_objects as go
from langgraph.types import Command
from src.graph import build_graph

st.set_page_config(page_title="Foresight", layout="wide")

COMPANY = "Stitch Fix"  # only company wired up in COMPANY_CONFIG so far


def fmt_pct(val):
    return f"{val:+.1f}%" if val is not None else "N/A"


# --- session state: persists across Streamlit reruns (every button click reruns the script) ---
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "stage" not in st.session_state:
    st.session_state.stage = "idle"  # idle -> interrupted -> done
if "result" not in st.session_state:
    st.session_state.result = {}
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

config = {"configurable": {"thread_id": st.session_state.thread_id}}

st.title("Foresight")
st.caption("Multi-agent revenue & churn intelligence")

# --- run button ---
if st.session_state.stage == "idle":
    st.write(f"Company: **{COMPANY}**")
    if st.button("Run analysis", type="primary"):
        with st.spinner("Collecting data, forecasting trend, predicting churn, synthesizing..."):
            result = st.session_state.graph.invoke({"company_name": COMPANY}, config=config)
        st.session_state.result = result
        st.session_state.stage = "interrupted" if "__interrupt__" in result else "done"
        st.rerun()
    st.stop()

result = st.session_state.result

# --- KPI row ---
st.subheader("Signals")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Quarterly YoY growth", fmt_pct(result.get("latest_yoy_growth_pct")))
c2.metric("Annual forecast growth", fmt_pct(result.get("forecast_growth_pct")))
churn_risk = result.get("churn_risk_score")
c3.metric("Churn risk (synthetic model)", f"{churn_risk:.1%}" if churn_risk is not None else "N/A")
auc = result.get("churn_model_auc")
c4.metric("Churn model AUC", f"{auc:.3f}" if auc is not None else "N/A")

# --- trend chart: history (solid) + forecast (dashed), connected at the seam ---
st.subheader("Revenue trend: history vs. forecast")
trend = result.get("trend_signals") or {}
history, forecast = trend.get("history", {}), trend.get("forecast", {})
if history:
    hist_years = sorted(history.keys())
    hist_vals = [history[y] for y in hist_years]
    fc_years = sorted(forecast.keys())
    fc_years_full = [hist_years[-1]] + fc_years
    fc_vals_full = [hist_vals[-1]] + [forecast[y] for y in fc_years]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_years, y=hist_vals, mode="lines+markers",
                              name="Actual", line=dict(color="#2a78d6")))
    fig.add_trace(go.Scatter(x=fc_years_full, y=fc_vals_full, mode="lines+markers",
                              name="Forecast", line=dict(color="#2a78d6", dash="dash")))
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=20), yaxis_title="Revenue ($)")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Not enough annual data to chart a trend.")

# --- churn drivers ---
st.subheader("Top churn risk drivers (synthetic customer model)")
drivers = result.get("churn_drivers") or []
if drivers:
    ordered = list(reversed(drivers))  # largest driver on top
    fig2 = go.Figure(go.Bar(
        x=[d["importance"] for d in ordered],
        y=[d["feature"] for d in ordered],
        orientation="h",
        marker_color="#eda100",
    ))
    fig2.update_layout(height=250, margin=dict(l=20, r=20, t=20, b=20), xaxis_title="Mean |SHAP value|")
    st.plotly_chart(fig2, use_container_width=True)

# --- insight synthesis verdict ---
st.subheader("Insight synthesis verdict")
summary = result.get("insight_summary") or {}
verdict = summary.get("verdict", "unknown")
badge_color = {"recovering": "green", "declining": "red", "stable": "blue", "uncertain": "gray"}.get(verdict, "gray")
st.markdown(f"**Verdict:** :{badge_color}[{verdict.upper()}]  (confidence: {summary.get('confidence')})")
st.write(summary.get("reasoning"))

# --- human review checkpoint: real buttons, real interrupt/resume ---
if st.session_state.stage == "interrupted":
    st.warning("Human review required before continuing to market research and roadmap generation.")
    b1, b2 = st.columns(2)
    if b1.button("Approve", type="primary"):
        with st.spinner("Running market research and generating roadmap..."):
            result = st.session_state.graph.invoke(Command(resume={"approved": True}), config=config)
        st.session_state.result = result
        st.session_state.stage = "done"
        st.rerun()
    if b2.button("Reject"):
        result = st.session_state.graph.invoke(Command(resume={"approved": False}), config=config)
        st.session_state.result = result
        st.session_state.stage = "done"
        st.rerun()
    st.stop()

# --- market trend + roadmap (only reached if approved) ---
if result.get("human_approved"):
    st.subheader("Market trend context")
    market = result.get("market_trend_context") or {}
    st.write(f"**Gap addressable:** {market.get('gap_addressable')}  (confidence: {market.get('confidence')})")
    st.write(market.get("market_context"))

    st.subheader("Roadmap recommendations")
    roadmap = result.get("roadmap_recommendations") or {}
    st.markdown(f"**{roadmap.get('overall_summary', '')}**")
    box_by_priority = {"high": st.error, "medium": st.warning, "low": st.info}
    for rec in roadmap.get("recommendations", []):
        box_fn = box_by_priority.get(rec.get("priority"), st.info)
        box_fn(f"**[{rec.get('priority', '').upper()}] {rec.get('title')}**\n\n{rec.get('rationale')}")
elif st.session_state.stage == "done":
    st.info("Review was declined — stopped before market research and roadmap generation.")

st.divider()
if st.button("Reset / run again"):
    for key in ("stage", "result", "thread_id"):
        st.session_state.pop(key, None)
    st.rerun()
