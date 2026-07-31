"""Entry point: runs the Foresight graph for one company and prints the result.

Includes the human review interrupt: the graph pauses after insight
synthesis, prints the verdict for approval, and only continues to market
research + roadmap generation if you type 'y'.
"""

from langgraph.types import Command
from src.graph import build_graph

if __name__ == "__main__":
    graph = build_graph()
    # A checkpointer needs a thread_id to know which paused run to resume.
    config = {"configurable": {"thread_id": "foresight-demo"}}

    result = graph.invoke({"company_name": "Stitch Fix"}, config=config)

    print("\n--- Trend forecast ---")
    if result.get("trend_signals"):
        print(f"revenue_decline_risk: {result['revenue_decline_risk']}")
        print(f"forecast_growth_pct: {result['forecast_growth_pct']:+.1f}%")
    else:
        print("Not enough annual data points to forecast a trend.")
    print(f"quarterly_decline_risk: {result.get('quarterly_decline_risk')}")

    print("\n--- Churn prediction (synthetic customer data) ---")
    print(f"churn_risk_score: {result['churn_risk_score']:.1%}")
    for d in result["churn_drivers"]:
        print(f"  {d['feature']}: {d['importance']}")

    print("\n--- Insight synthesis ---")
    summary = result.get("insight_summary") or {}
    print(f"Verdict: {summary.get('verdict')} (confidence: {summary.get('confidence')})")
    print(f"Reasoning: {summary.get('reasoning')}")

    # If the graph hit the interrupt, invoke() returns here with an
    # "__interrupt__" key instead of continuing past human_review.
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("\n=== HUMAN REVIEW REQUIRED ===")
        print(payload["message"])
        print(f"Verdict to review: {payload['verdict']} (confidence: {payload['confidence']})")
        answer = input("\nApprove and continue to market research + roadmap? [y/n]: ")
        approved = answer.strip().lower().startswith("y")

        # Resume from exactly where human_review paused, with this decision.
        result = graph.invoke(Command(resume={"approved": approved}), config=config)

    if result.get("human_approved"):
        print("\n--- Market trend context ---")
        market = result.get("market_trend_context") or {}
        print(f"Gap addressable: {market.get('gap_addressable')} (confidence: {market.get('confidence')})")
        print(market.get("market_context"))

        print("\n--- Roadmap recommendations ---")
        roadmap = result.get("roadmap_recommendations") or {}
        print(roadmap.get("overall_summary"))
        for rec in roadmap.get("recommendations", []):
            print(f"  [{rec.get('priority')}] {rec.get('title')} — {rec.get('rationale')}")
    else:
        print("\nReview declined — stopped before market research and roadmap generation.")
