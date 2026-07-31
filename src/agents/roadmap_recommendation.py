"""
Roadmap Recommendation agent.

The final agent: combines the trend verdict, churn risk drivers, and
external market context into a short, prioritized roadmap — the actual
deliverable a PM would take into a planning meeting. This is where the
three previously-separate threads (financial trend, customer churn, market
context) finally get integrated into one output.
"""

import json
import os
import requests
from dotenv import load_dotenv
from src.utils import parse_llm_json

load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-sonnet-5"

SYSTEM_PROMPT = """You are a product strategy consultant. You are given a \
verdict on whether a company's revenue is declining or recovering, the top \
drivers of customer churn risk (from a separate model), and external market \
context on whether the underlying gap is addressable. Turn this into a short, \
prioritized roadmap: exactly 3 recommendations, ranked by priority, each \
grounded in the SPECIFIC evidence given — not generic advice that could apply \
to any company.

Respond with ONLY valid JSON, no other text, in exactly this shape:
{
  "recommendations": [
    {"title": "...", "priority": "high" | "medium" | "low", "rationale": "1-2 sentences citing specific evidence"}
  ],
  "overall_summary": "one sentence a PM could put at the top of a roadmap doc"
}"""


def _build_roadmap_prompt(state: dict) -> str:
    summary = state.get("insight_summary") or {}
    market = state.get("market_trend_context") or {}

    return f"""Trend verdict: {summary.get("verdict")} (confidence: {summary.get("confidence")})
Trend reasoning: {summary.get("reasoning")}

Churn risk score: {state.get("churn_risk_score")}
Top churn drivers: {state.get("churn_drivers")}

Market context: {market.get("market_context")}
Gap addressable per market research: {market.get("gap_addressable")}
Supporting evidence: {market.get("supporting_evidence")}

Produce the prioritized roadmap."""


def roadmap_recommendation_agent(state: dict) -> dict:
    payload = {
        "model": MODEL,
        "max_tokens": 800,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_roadmap_prompt(state)},
        ],
    }

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY')}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        raw_text = response.json()["choices"][0]["message"]["content"]
        result = parse_llm_json(raw_text)
    except json.JSONDecodeError as e:
        print(f"[roadmap] Model response wasn't valid JSON ({e})")
        print(f"[roadmap] Raw response (first 500 chars): {raw_text[:500]!r}")
        result = {"recommendations": [], "overall_summary": f"Roadmap response could not be parsed ({e})."}
    except Exception as e:
        print(f"[roadmap] Failed ({e.__class__.__name__}: {e}) — no roadmap generated")
        result = {"recommendations": [], "overall_summary": f"Roadmap generation failed: {e}"}

    print(f"[roadmap] {result.get('overall_summary')}")
    for rec in result.get("recommendations", []):
        print(f"  [{rec.get('priority')}] {rec.get('title')}")

    return {"roadmap_recommendations": result}
