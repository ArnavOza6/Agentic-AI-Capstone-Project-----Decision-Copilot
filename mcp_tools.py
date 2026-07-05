"""
mcp_tools.py

Client-side connector to our server.py MCP server.
The Researcher agent imports `get_mcp_tools()` and passes the result
straight into its tool-calling LLM (via .bind_tools()).

"""

import os
from langchain_mcp_adapters.client import MultiServerMCPClient


server_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "server.py"
)


def build_mcp_client() -> MultiServerMCPClient:
    """
    Builds (but does not connect) the MCP client config.
    Add more servers here later if you build more MCP tools.
    """
    return MultiServerMCPClient(
        {
            "search": {
                "command": "python",
                "args": [server_PATH],
                "transport": "stdio",
            }
        }
    )


async def get_mcp_tools():
    """
    Connect to all configured MCP servers and return their tools
    as a flat list of LangChain-compatible tool objects.
    Call this once at startup (it's async, so must be awaited from
    an async context — see main.py).
    """
    client = build_mcp_client()
    tools = await client.get_tools()
    return tools