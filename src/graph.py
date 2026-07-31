"""
Graph wiring for the Foresight POC.

Currently just: orchestrator -> data_collection -> (quality gate) -> end.
Later steps will insert churn_prediction, market_trend, insight_synthesis,
human_review, and roadmap nodes between data_collection and the end.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from src.state import ForesightState
from src.agents.data_collection import data_collection_agent
from src.agents.trend_forecasting import trend_forecasting_agent
from src.agents.churn_prediction import churn_prediction_agent
from src.agents.insight_synthesis import insight_synthesis_agent
from src.agents.human_review import human_review_node, route_after_human_review
from src.agents.market_trend import market_trend_agent
from src.agents.roadmap_recommendation import roadmap_recommendation_agent


def orchestrator(state: dict) -> dict:
    """For now, the orchestrator just logs the plan. It'll grow into a real
    router once there are multiple agents to choose between."""
    print(f"[orchestrator] Starting pipeline for {state['company_name']}")
    return {}


def route_after_data_collection(state: dict) -> str:
    """This function IS the conditional edge — it inspects state and returns
    the name of whichever node should run next."""
    if state.get("data_quality_ok"):
        return "continue"
    return "halt"


def build_graph():
    graph = StateGraph(ForesightState)

    graph.add_node("orchestrator", orchestrator)
    graph.add_node("data_collection", data_collection_agent)
    graph.add_node("trend_forecasting", trend_forecasting_agent)
    graph.add_node("churn_prediction", churn_prediction_agent)
    graph.add_node("insight_synthesis", insight_synthesis_agent)
    graph.add_node("human_review", human_review_node)
    graph.add_node("market_trend", market_trend_agent)
    graph.add_node("roadmap_recommendation", roadmap_recommendation_agent)

    graph.set_entry_point("orchestrator")
    graph.add_edge("orchestrator", "data_collection")

    # Conditional edge: route_after_data_collection decides where to go next.
    # "halt" ends the graph — no point forecasting on bad data.
    graph.add_conditional_edges(
        "data_collection",
        route_after_data_collection,
        {"continue": "trend_forecasting", "halt": END},
    )
    graph.add_edge("trend_forecasting", "churn_prediction")
    graph.add_edge("churn_prediction", "insight_synthesis")
    graph.add_edge("insight_synthesis", "human_review")

    # Second conditional gate: nothing reaches market research or the
    # roadmap without explicit human approval at the interrupt.
    graph.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {"continue": "market_trend", "halt": END},
    )
    graph.add_edge("market_trend", "roadmap_recommendation")
    graph.add_edge("roadmap_recommendation", END)

    # A checkpointer is REQUIRED for interrupt() to work — it's what lets
    # state persist across the pause so graph.invoke(Command(resume=...))
    # can pick up exactly where human_review left off.
    return graph.compile(checkpointer=MemorySaver())
