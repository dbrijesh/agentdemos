"""
=============================================================
Day 3 – Tool & MCP Design | Topic: MCP Server Pattern
Framework: MCP SDK (Python) + Gemini 2.0 Flash
=============================================================

MCP = Model Context Protocol (by Anthropic)
An open standard for connecting LLMs to external tools and data.

Why MCP?
--------
  Before MCP: every LLM integration needed custom glue code.
  With MCP:   a single server exposes tools, resources, and prompts
              that ANY MCP-compatible client can use.

MCP server components
---------------------
  Tools     – Functions the LLM can call (like OpenAI function calling)
  Resources – Read-only data the LLM can access (files, DB rows, URLs)
  Prompts   – Reusable prompt templates with parameters

Communication
-------------
  Client <--> Server via JSON-RPC 2.0 over:
    • stdio    (subprocess, most common for local tools)
    • HTTP/SSE (remote servers)

This file shows:
  Part A: A standalone MCP server with 3 tools
  Part B: Calling MCP tools from an agent (stdio transport simulation)
"""

import asyncio
import json
import os
from datetime import date

import requests
from dotenv import load_dotenv

load_dotenv()
CURRENT_YEAR = date.today().year


# ===============================================================================
# Part A: MCP Server Definition
# ===============================================================================

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp import types as mcp_types

    mcp_server = Server("hexaware-tools-v1")

    @mcp_server.list_tools()
    async def list_tools() -> list[mcp_types.Tool]:
        """Declare tools this server provides."""
        return [
            mcp_types.Tool(
                name="search_web",
                description="Search the web for current information using Tavily.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string",
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Number of results (default 3)",
                            "default": 3,
                        },
                    },
                    "required": ["query"],
                },
            ),
            mcp_types.Tool(
                name="send_notification",
                description="Send a push notification via Pushover.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "title":   {"type": "string", "description": "Notification title"},
                        "message": {"type": "string", "description": "Notification body"},
                    },
                    "required": ["title", "message"],
                },
            ),
            mcp_types.Tool(
                name="get_weather",
                description="Get current weather for a city.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                    },
                    "required": ["city"],
                },
            ),
        ]

    @mcp_server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[mcp_types.TextContent]:
        """Handle tool execution requests."""
        if name == "search_web":
            from tavily import TavilyClient
            client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
            results = client.search(arguments["query"],
                                    max_results=arguments.get("max_results", 3))
            text = "\n\n".join(
                f"[{i+1}] {r['title']}\n{r['content'][:300]}"
                for i, r in enumerate(results.get("results", []))
            )
            return [mcp_types.TextContent(type="text", text=text or "No results.")]

        elif name == "send_notification":
            resp = requests.post(
                "https://api.pushover.net/1/messages.json",
                data={
                    "token":   os.getenv("PUSHOVER_APP_TOKEN"),
                    "user":    os.getenv("PUSHOVER_USER_KEY"),
                    "title":   arguments["title"],
                    "message": arguments["message"],
                },
                timeout=10,
            )
            result = "Sent successfully" if resp.status_code == 200 else f"Failed: {resp.text}"
            return [mcp_types.TextContent(type="text", text=result)]

        elif name == "get_weather":
            city = arguments["city"]
            geo  = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1}, timeout=10,
            ).json()
            locs = geo.get("results", [])
            if not locs:
                return [mcp_types.TextContent(type="text", text=f"City '{city}' not found")]
            loc = locs[0]
            wx  = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={"latitude": loc["latitude"], "longitude": loc["longitude"],
                        "current_weather": True}, timeout=10,
            ).json()
            cw   = wx.get("current_weather", {})
            text = f"{loc['name']}: {cw.get('temperature')}°C, code {cw.get('weathercode')}"
            return [mcp_types.TextContent(type="text", text=text)]

        return [mcp_types.TextContent(type="text", text=f"Unknown tool: {name}")]

    MCP_AVAILABLE = True

except ImportError:
    MCP_AVAILABLE = False
    print("  [!] mcp package not installed. Run: pip install mcp")
    print("  Showing MCP concepts and stub implementations.\n")


# ===============================================================================
# Part B: MCP Tool Schemas -> LangChain tools (client-side pattern)
# ===============================================================================
# In a real MCP integration, the client discovers tool schemas from the server
# at startup and converts them to framework-native tool objects.

from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


def _mcp_search_web(query: str, max_results: int = 3) -> str:
    """Backed by the MCP server's search_web tool."""
    from tavily import TavilyClient
    try:
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=max_results)
        return "\n\n".join(
            f"[{i+1}] {r['title']}\n{r['content'][:300]}"
            for i, r in enumerate(results.get("results", []))
        ) or "No results."
    except Exception as e:
        return f"Error: {e}"


class SearchInput(BaseModel):
    query: str = Field(description="Search query")
    max_results: int = Field(default=3, description="Max results")

mcp_search_tool = StructuredTool.from_function(
    func=_mcp_search_web,
    name="search_web",
    description="Search the web. Backed by MCP server 'hexaware-tools-v1'.",
    args_schema=SearchInput,
)


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 3 – MCP Server Pattern Demo")
    print("="*64)

    print("\n[MCP Server: Tool manifest]")
    tools_manifest = [
        {
            "name": "search_web",
            "description": "Search the web for current information.",
            "params": {"query": "string (required)", "max_results": "int (default 3)"},
        },
        {
            "name": "send_notification",
            "description": "Push notification via Pushover.",
            "params": {"title": "string", "message": "string"},
        },
        {
            "name": "get_weather",
            "description": "Current weather for a city.",
            "params": {"city": "string"},
        },
    ]
    for t in tools_manifest:
        print(f"\n  Tool: {t['name']}")
        print(f"    Description: {t['description']}")
        print(f"    Parameters: {t['params']}")

    print("\n[Client: Using MCP-backed tool via LangChain]")
    result = _mcp_search_web(f"MCP Model Context Protocol Anthropic {CURRENT_YEAR}")
    print(f"  Result (excerpt): {result[:400]}")

    if MCP_AVAILABLE:
        print("\n[To run the MCP server standalone]:")
        print("  python -c \"import asyncio; from 02_mcp_server_pattern import mcp_server, stdio_server; asyncio.run(stdio_server(mcp_server))\"")
    else:
        print("\n[Install MCP SDK]: pip install mcp")


if __name__ == "__main__":
    run_demo()
