"""
agents/researcher.py

The Researcher agent. Uses the web_search MCP tool in a manual
tool-calling loop 

Failure handling built in here: if the search tool errors out or
finds nothing, we fall back to the LLM's own general knowledge and
flag research_confidence as "low" instead of crashing.
"""

from config import get_llm
from state import GraphState

MAX_TOOL_CALLS = 3  # so the loop can't run forever

SYSTEM_PROMPT = """You are a research assistant helping with a real-world
decision (buying something, choosing between options, etc).

You have a web_search tool. Use it to find real, current options and facts
relevant to the user's constraints. You may call it more than once if you
need to refine your search, but keep it efficient.

Once you have enough information, respond with a clear plain-text summary
of what you found: real options, key facts, prices/specs if found, and
anything relevant to the constraints. Do not use JSON - just clear prose.
"""


async def researcher_node(state: GraphState, search_tool) -> dict:
    """
    search_tool is passed in from graph.py, which loads it once at
    startup via mcp_tools.get_mcp_tools() and hands it to this node.
    """
    llm = get_llm(temperature=0.2)
    llm_with_tools = llm.bind_tools([search_tool])

    constraints_text = state["constraints"].get("raw_summary", state["user_query"])

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Constraints: {constraints_text}"},
    ]

    research_failed = False

    for _ in range(MAX_TOOL_CALLS):
        try:
            response = llm_with_tools.invoke(messages)
        except Exception as e:
            research_failed = True
            break

        messages.append(response)

        
        if not response.tool_calls:
            findings = response.content
            return {
                "research_notes": [findings],
                "research_confidence": "low" if research_failed else "high",
                "next_agent": "comparator",
            }

        # LLM wants to call the search tool - execute it for real
        for tool_call in response.tool_calls:
            result = await search_tool.ainvoke(tool_call["args"])

            # Check for our known failure markers from search_server.py
            if "SEARCH_ERROR" in str(result) or "NO_RESULTS_FOUND" in str(result):
                research_failed = True

            messages.append({
                "role": "tool",
                "content": str(result),
                "tool_call_id": tool_call["id"],
            })

    # Loop exhausted without a clean final answer - fallback to general knowledge, clearly flagged as low confidence.
    fallback_prompt = (
        f"Web search was unreliable. Based on your own general knowledge, "
        f"give a brief best-effort summary of options for: {constraints_text}. "
        f"Clearly note this is not based on live search results."
    )
    fallback_response = llm.invoke([{"role": "user", "content": fallback_prompt}])

    return {
        "research_notes": [fallback_response.content],
        "research_confidence": "low",
        "next_agent": "comparator",
    }