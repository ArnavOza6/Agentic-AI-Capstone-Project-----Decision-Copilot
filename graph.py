"""
graph.py

Wires all 4 agents + the Supervisor into one compiled
StateGraph. build_graph() is async because loading the MCP search tool
requires an await .
"""

import functools
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from state import GraphState
from mcp_tools import get_mcp_tools
from supervisor import route_next, human_review_node
from agents.clarifier import clarifier_node
from agents.researcher import researcher_node
from agents.comparator import comparator_node
from agents.critic import critic_node

# Every destination route_next could return, mapped to itself.

ROUTE_MAP = {
    "clarifier": "clarifier",
    "researcher": "researcher",
    "comparator": "comparator",
    "critic": "critic",
    "human_review": "human_review",
    END: END,
}


async def build_graph():
    # Load the search tool once, here, before building the graph.
    tools = await get_mcp_tools()
    search_tool = next(t for t in tools if t.name == "web_search")

    # researcher_node normally takes (state, search_tool), search tool is prefilled so the researcher tool can be called with just the state like every other node.
    researcher_bound = functools.partial(researcher_node, search_tool=search_tool)

    builder = StateGraph(GraphState)

    builder.add_node("clarifier", clarifier_node)
    builder.add_node("researcher", researcher_bound)
    builder.add_node("comparator", comparator_node)
    builder.add_node("critic", critic_node)
    builder.add_node("human_review", human_review_node)

    # Always start at the Clarifier
    builder.add_edge(START, "clarifier")

    # After EVERY node, route based on what that node wrote to next_agent or END.
    builder.add_conditional_edges("clarifier", route_next, ROUTE_MAP)
    builder.add_conditional_edges("researcher", route_next, ROUTE_MAP)
    builder.add_conditional_edges("comparator", route_next, ROUTE_MAP)
    builder.add_conditional_edges("critic", route_next, ROUTE_MAP)
    builder.add_conditional_edges("human_review", route_next, ROUTE_MAP)

    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    return graph