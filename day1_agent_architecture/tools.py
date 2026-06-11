"""
Shared tools for Day 1 Agent Architecture demos.

Provides two tools in multiple formats:
  - search_web    : Tavily web search
  - send_notification : Pushover push notifications

Formats available:
  - Raw Python functions (OpenAI SDK manual loop)
  - LangChain @tool decorated (LangChain / LangGraph)
  - OPENAI_TOOLS schema list (for OpenAI-style tool_choice)
  - TOOL_MAP dict for dispatching by name
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()


# --- Raw Python functions ------------------------------------------------------

def search_web(query: str, max_results: int = 3) -> str:
    """Search the web for current information using Tavily."""
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    resp = client.search(query, max_results=max_results)
    snippets = [
        f"[{i+1}] {r['title']}\n{r['content'][:400]}"
        for i, r in enumerate(resp.get("results", []))
    ]
    return "\n\n".join(snippets) if snippets else "No results found."


def send_notification(title: str, message: str) -> str:
    """Send a push notification to the user's device via Pushover."""
    payload = {
        "token": os.getenv("PUSHOVER_APP_TOKEN"),
        "user":  os.getenv("PUSHOVER_USER_KEY"),
        "title": title,
        "message": message,
    }
    resp = requests.post(
        "https://api.pushover.net/1/messages.json",
        data=payload,
        timeout=10,
    )
    if resp.status_code == 200:
        return f"[OK] Notification '{title}' sent successfully."
    return f"[FAIL] Notification failed ({resp.status_code}): {resp.text}"


# --- OpenAI-compatible tool schema list ---------------------------------------

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for up-to-date information on any topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query string.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default 3).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_notification",
            "description": "Send a push notification to the user's mobile device via Pushover.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title":   {"type": "string", "description": "Notification title."},
                    "message": {"type": "string", "description": "Notification body text."},
                },
                "required": ["title", "message"],
            },
        },
    },
]

# Dispatch map: tool_name -> callable
TOOL_MAP = {
    "search_web":         search_web,
    "send_notification":  send_notification,
}


# --- LangChain @tool decorated versions ---------------------------------------

def get_langchain_tools():
    """Return LangChain-compatible tool objects."""
    from langchain_core.tools import tool as lc_tool

    @lc_tool
    def lc_search_web(query: str) -> str:
        """Search the web for current information using Tavily."""
        return search_web(query)

    @lc_tool
    def lc_send_notification(title: str, message: str) -> str:
        """Send a push notification via Pushover."""
        return send_notification(title, message)

    return [lc_search_web, lc_send_notification]
