"""
Human Review Checkpoint.

A real LangGraph interrupt — execution actually PAUSES here and control
returns to whoever is running the graph, matching the "nothing reaches the
roadmap without a human sign-off" design from the original architecture.

This requires the graph to be compiled with a checkpointer (see graph.py)
so state can persist across the pause, and callers must invoke() with a
config containing a thread_id, then resume with Command(resume=...) — see
run_poc.py for the full pattern.
"""

from langgraph.types import interrupt


def human_review_node(state: dict) -> dict:
    summary = state.get("insight_summary") or {}

    # Execution genuinely stops on this line until someone calls
    # graph.invoke(Command(resume=...)) with the same thread_id.
    decision = interrupt({
        "message": "Review the insight synthesis verdict before continuing "
                   "to market research and roadmap generation.",
        "verdict": summary.get("verdict"),
        "confidence": summary.get("confidence"),
        "reasoning": summary.get("reasoning"),
        "roadmap_framing": summary.get("roadmap_framing"),
    })

    approved = bool(decision.get("approved"))
    print(f"[human_review] Decision received: {'approved' if approved else 'rejected'}")
    return {"human_approved": approved}


def route_after_human_review(state: dict) -> str:
    return "continue" if state.get("human_approved") else "halt"
