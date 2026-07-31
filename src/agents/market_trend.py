"""
Market Trend agent.

Takes the internal verdict (and its top churn risk driver) and searches the
real web for external context — industry commentary, competitor moves,
analyst coverage — to check whether the internal gap is realistically
addressable, not just asserted.

Uses OpenRouter's `openrouter:web_search` server tool rather than the older
(now deprecated) `:online` model suffix / `web` plugin: the model decides
when and what to search, OpenRouter executes the search server-side using
Exa, and returns a single grounded response — no separate search API or
client-side tool loop needed on our end.
"""

import json
import os
import requests
from dotenv import load_dotenv
from src.utils import parse_llm_json

load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-sonnet-5"

SYSTEM_PROMPT = """You are a market research analyst. You are given a company's \
internal financial verdict and its top customer churn risk driver, and you must \
search the web for REAL, CURRENT external context — industry trends, competitor \
actions, analyst commentary — that helps assess whether the internal gap \
identified is realistically addressable.

Search first, then answer. Ground every claim in what you actually found — do \
not speculate or use prior knowledge alone. Name the source (publication or \
site) for each claim.

Respond with ONLY valid JSON, no other text, in exactly this shape:
{
  "market_context": "2-4 sentences summarizing what you found, naming sources inline",
  "gap_addressable": true | false,
  "supporting_evidence": ["short bullet", "short bullet"],
  "confidence": "high" | "medium" | "low"
}"""


def _build_query_prompt(state: dict) -> str:
    summary = state.get("insight_summary") or {}
    churn_drivers = state.get("churn_drivers") or []
    top_driver = churn_drivers[0]["feature"] if churn_drivers else "unknown"

    return f"""Company: {state.get("company_name")}
Internal verdict: {summary.get("verdict")} (confidence: {summary.get("confidence")})
Internal reasoning: {summary.get("reasoning")}
Top churn risk driver (from a separate customer model): {top_driver}

Search for current, real news and analyst commentary on this company's \
industry and competitive position. Assess: does the external market context \
support or contradict the internal verdict, and does it suggest the \
identified gap is realistically addressable?"""


def market_trend_agent(state: dict) -> dict:
    payload = {
        "model": MODEL,
        "max_tokens": 2000,  # search responses run longer than plain completions —
                              # 800 truncated mid-JSON in an earlier run
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_query_prompt(state)},
        ],
        "tools": [
            {"type": "openrouter:web_search", "parameters": {"engine": "exa", "max_results": 5}}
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
        # The request succeeded but the model's output wasn't valid JSON —
        # print what actually came back so this is diagnosable without
        # another round trip, rather than hiding the raw response.
        print(f"[market_trend] Model response wasn't valid JSON ({e})")
        print(f"[market_trend] Raw response (first 500 chars): {raw_text[:500]!r}")
        result = {
            "market_context": f"Market research response could not be parsed ({e}); "
                               f"roadmap generated without external context.",
            "gap_addressable": None,
            "supporting_evidence": [],
            "confidence": "low",
        }
    except Exception as e:
        # A billing hiccup or transient API failure on this ONE agent
        # shouldn't crash the whole pipeline — degrade gracefully, same
        # pattern as the SEC EDGAR live/fixture fallback earlier. The
        # roadmap agent still runs, just without external market context.
        print(f"[market_trend] Failed ({e.__class__.__name__}: {e}) — "
              f"continuing without market context")
        result = {
            "market_context": f"Market research unavailable ({e.__class__.__name__}: {e}); "
                               f"roadmap generated without external context.",
            "gap_addressable": None,
            "supporting_evidence": [],
            "confidence": "low",
        }

    print(f"[market_trend] Gap addressable: {result.get('gap_addressable')} "
          f"(confidence: {result.get('confidence')})")
    print(f"[market_trend] {result.get('market_context')}")

    return {"market_trend_context": result}
