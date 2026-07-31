"""
Insight Synthesis agent.

The trend forecasting agent produces two signals that can genuinely
disagree — this happened for real with Stitch Fix's FY2026 data (annual
model said declining, quarterly said recovering). Reconciling that into
ONE clear, evidence-based verdict is a reasoning task, not an arithmetic
one — weighing which signal reflects more current information, and
committing to an answer rather than reporting both sides neutrally. That's
why this agent calls Claude directly instead of adding more hand-written
rules on top of the existing thresholds.

Scope note: this agent reconciles the two REVENUE TREND signals only. The
churn model runs on a separate synthetic customer dataset (see the privacy
discussion earlier in this project) — mixing it into this same verdict
would blend two unrelated data sources. Churn gets folded in later, at the
roadmap agent, where it's presented as its own distinct piece of evidence.
"""

import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from src.utils import parse_llm_json

load_dotenv()  # must run before OpenAI() reads OPENROUTER_API_KEY from the environment

# OpenRouter's API is OpenAI-compatible — same client library, just a
# different base_url and a provider-prefixed model name. Nothing else about
# this agent changes: same prompt, same JSON parsing, same state contract.
MODEL = "anthropic/claude-sonnet-5"

SYSTEM_PROMPT = """You are a business intelligence analyst. You are given two \
revenue trend signals for the same company that may disagree, and your job is \
to reconcile them into ONE clear, decisive verdict a roadmap decision-maker can \
act on — not to present both sides neutrally.

Explicitly weigh which signal reflects more CURRENT information (an annual \
figure can be up to 12 months stale; a quarterly figure is much more recent, \
but the quarterly signal is also known to produce occasional false positives \
during highly volatile periods). Cite the specific numbers you were given. Do \
not hedge if the evidence clearly favors one interpretation.

Respond with ONLY valid JSON, no other text, in exactly this shape:
{
  "verdict": "declining" | "recovering" | "stable" | "uncertain",
  "confidence": "high" | "medium" | "low",
  "reasoning": "2-3 sentences citing the specific numbers given",
  "roadmap_framing": "one sentence a PM could put directly in a roadmap doc"
}"""


def _build_evidence_prompt(state: dict) -> str:
    trend = state.get("trend_signals") or {}
    quarterly_history = state.get("quarterly_trend_history") or {}

    return f"""ANNUAL MODEL (long-run trend, fit on confirmed 10-K filings only):
- Annual revenue history: {trend.get("history")}
- Forecast for next fiscal year: {trend.get("forecast")}
- Forecast growth: {state.get("forecast_growth_pct")}%
- Flags decline risk: {state.get("revenue_decline_risk")}
- Caveat: based on the most recently FILED annual report, which can be up to 12 months stale.

QUARTERLY LEADING INDICATOR (each quarter vs the same quarter one year prior):
- Latest quarter YoY growth: {state.get("latest_yoy_growth_pct")}%
- Deceleration vs prior quarter: {state.get("yoy_deceleration_pts")} points
- Recent quarters: {quarterly_history.get("recent_quarters")}
- Consecutive quarters of positive growth: {quarterly_history.get("consecutive_positive_quarters")}
- Flags decline risk: {state.get("quarterly_decline_risk")}
- Caveat: known to produce occasional false positives right after a sharp shock/rebound (e.g. a pandemic-driven swing).

Reconcile these into one verdict."""


def insight_synthesis_agent(state: dict) -> dict:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
    prompt = _build_evidence_prompt(state)

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=500,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    raw_text = response.choices[0].message.content

    try:
        result = parse_llm_json(raw_text)
    except json.JSONDecodeError:
        print(f"[insight_synthesis] Could not parse model output as JSON: {raw_text[:200]}")
        result = {
            "verdict": "uncertain", "confidence": "low",
            "reasoning": "Model output could not be parsed.", "roadmap_framing": "",
        }

    print(f"[insight_synthesis] Verdict: {result['verdict']} (confidence: {result['confidence']})")
    print(f"[insight_synthesis] Reasoning: {result['reasoning']}")

    return {"insight_summary": result}
