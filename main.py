"""
main.py

Entry point.

Builds the graph, runs it with a user query, and handles pausing/
resuming whenever the graph hits an interrupt() (Clarifier questions,
or the human_review step after too many Critic rejections).
"""

import asyncio
from langgraph.types import Command
from graph import build_graph


def make_initial_state(user_query: str) -> dict:
    """All fields need a starting value - LangGraph doesn't auto-fill
    fields we haven't written to yet."""
    return {
        "user_query": user_query,
        "constraints": {},
        "needs_clarification": False,
        "research_notes": [],
        "research_confidence": None,
        "comparison_table": {},
        "critic_feedback": None,
        "critic_approved": False,
        "next_agent": "clarifier",
        "retry_count": 0,
        "needs_human_review": False,
    }


async def main():
    graph = await build_graph()

    user_query = input("What decision do you need help with?\n> ")

    config = {"configurable": {"thread_id": "decision-1"}}
    result = await graph.ainvoke(make_initial_state(user_query), config=config)

    # Keep resuming as long as the graph is paused on an interrupt
    while "__interrupt__" in result:
        interrupt_data = result["__interrupt__"][0].value
        print("\n--- Input needed ---")
        print(interrupt_data)

        human_answer = input("\nYour answer: ")
        result = await graph.ainvoke(Command(resume=human_answer), config=config)

    print("\n=== FINAL COMPARISON ===")
    print(result["comparison_table"].get("raw_text", "No comparison generated."))
    print("\n=== CRITIC NOTES ===")
    print(result.get("critic_feedback", ""))


asyncio.run(main())