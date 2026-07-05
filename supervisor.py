"""
supervisor.py

Deterministic routing logic. Each agent already decides its own
next_agent value - the Supervisor's job is just to
read that field and route accordingly. No extra LLM call needed here.

Also defines the human_review node - reached when the Critic gives up
after too many retries.
"""

from langgraph.types import interrupt
from langgraph.graph import END
from state import GraphState


def route_next(state: GraphState) -> str:
    """
    Conditional edge function. LangGraph calls this after every agent
    node finishes, and sends execution to whatever node name this
    function returns.
    """
    next_agent = state.get("next_agent", "clarifier")

    if next_agent == "end":
        return END

    return next_agent


def human_review_node(state: GraphState) -> dict:
    """
    Reached when Critic has rejected the work MAX_RETRIES times.
    Pauses the graph and asks a human to decide how to proceed.
    """
    human_decision = interrupt({
        "message": "The Critic rejected this comparison multiple times.",
        "critic_feedback": state["critic_feedback"],
        "current_comparison": state["comparison_table"],
        "options": ["accept_anyway", "retry_again"],
    })

    if human_decision == "retry_again":
        return {
            "retry_count": 0,  # reset so it gets a fresh set of attempts
            "needs_human_review": False,
            "next_agent": "researcher",
        }

    # accept_anyway (or any other response) - just end with what we have
    return {
        "needs_human_review": False,
        "critic_approved": True,
        "next_agent": "end",
    }