"""
server.py

standalone web search server for decision copilot.

"""

import os
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from tavily import TavilyClient

load_dotenv()

TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
if not TAVILY_API_KEY:
    raise RuntimeError(
        "TAVILY_API_KEY not set. Get a free key at https://tavily.com "
        "and export it: export TAVILY_API_KEY=tvly-xxxx"
    )

tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

mcp = FastMCP("SearchServer")


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web for current, real-world information on a topic.
    Use this whenever you need up-to-date facts, prices, reviews,
    specs, or comparisons that you can't be certain about from memory.
    
    Args:
        query: A short, specific search query 
        max_results: How many results to return (default 5)

    Returns:
        A formatted string of search results (title, url, short snippet each).
    """
    try:
        response = tavily_client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",
        )
    except Exception as e:
        return f"SEARCH_ERROR: {str(e)}"

    results = response.get("results", [])
    if not results:
        return "NO_RESULTS_FOUND"

    formatted = []
    for r in results:
        formatted.append(
            f"Title: {r.get('title')}\n"
            f"URL: {r.get('url')}\n"
            f"Snippet: {r.get('content', '')[:400]}\n"
        )
    return "\n---\n".join(formatted)
mcp.run(transport="stdio")