"""
=============================================================
Day 1 – Agent Architecture | Pattern: ReAct
Framework: OpenAI Agents SDK  (Gemini 2.5 Flash)
=============================================================

The OpenAI Agents SDK (pip install openai-agents) is a higher-level
framework that handles the ReAct loop automatically. You describe
WHAT the agent should do; the SDK wires up the tool-call loop.

Contrast with 01_react_openai_sdk.py which builds the loop by hand.

SDK core concepts
-----------------
  Agent          – combines a model + instructions + tools
  @function_tool – turns a plain Python function into an agent tool
                   (type hints -> JSON schema, docstring -> description)
  Runner         – drives the agent loop; supports sync and async
  RunResult      – holds .final_output and .new_messages (full trace)

How the ReAct loop works internally
------------------------------------
  Runner.run_sync(agent, query)
    -> POST /chat/completions  (messages + tool schemas)
    <- AIMessage  (may contain tool_calls)
    -> execute each tool call in Python
    -> append ToolMessage results
    -> repeat until no more tool_calls
    -> return final AIMessage content as .final_output

Gemini is accessed through Google's OpenAI-compatible endpoint
so no model changes are needed — only the client base_url differs.

Tools
-----
  search_web        – Tavily real-time web search
  send_notification – Pushover push notification
"""

import os
from datetime import date

import requests
from dotenv import load_dotenv
from langsmith import traceable
from openai import AsyncOpenAI
from agents import (
    Agent,
    Runner,
    function_tool,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)

load_dotenv()

# -- LangSmith -----------------------------------------------------------------
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-ReAct")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

# -- Configure SDK to use Gemini via OpenAI-compatible endpoint ----------------
_gemini_client = AsyncOpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
set_default_openai_client(_gemini_client)
set_default_openai_api("chat_completions")   # Gemini uses chat, not responses
set_tracing_disabled(True)                   # use LangSmith instead


# -- Tools (decorated with @function_tool) -------------------------------------
# Type hints become the JSON schema; docstring becomes the tool description.

@function_tool
def search_web(query: str, max_results: int = 3) -> str:
    """Search the web for current, real-time information using Tavily."""
    try:
        from tavily import TavilyClient
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=max_results)
        return "\n\n".join(
            f"[{i+1}] {r['title']}\n{r['content'][:400]}"
            for i, r in enumerate(results.get("results", []))
        ) or "No results found."
    except Exception as e:
        return f"Search error: {e}"


@function_tool
def send_notification(title: str, message: str) -> str:
    """Send a push notification to the user via Pushover."""
    try:
        resp = requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token":   os.getenv("PUSHOVER_APP_TOKEN"),
                "user":    os.getenv("PUSHOVER_USER_KEY"),
                "title":   title,
                "message": message,
            },
            timeout=10,
        )
        return "Notification sent." if resp.status_code == 200 else f"Failed: {resp.text}"
    except Exception as e:
        return f"Notification error: {e}"


# -- Agent definition ----------------------------------------------------------

react_research_agent = Agent(
    name="ReAct Research Agent",
    instructions=(
        f"Today's date is {date.today().strftime('%B %d, %Y')}. "
        "You are a research assistant with live internet access via the search_web tool. "
        "Your training data ends in early 2024, so anything after that MUST be looked up. "
        "RULE: call search_web immediately for any question about news, recent releases, "
        "current state of a project, or anything that may have changed — do NOT answer "
        "from memory for such questions. Never claim you cannot search; use the tool.\n\n"
        "Tools:\n"
        "  - search_web: live Tavily web search\n"
        "  - send_notification: send a Pushover push notification\n"
    ),
    tools=[search_web, send_notification],
    model="gemini-2.5-flash",
)


# -- ReAct runner --------------------------------------------------------------

@traceable(name="ReAct-OpenAIAgentsSDK")
def react_agent(query: str) -> str:
    """Run the OpenAI Agents SDK ReAct agent synchronously."""
    print(f"\n{'='*64}")
    print(f"  ReAct Agent  |  OpenAI Agents SDK + Gemini 2.5 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}\n")

    result = Runner.run_sync(react_research_agent, query)

    # Show the tool-call trace from new_items
    for item in result.new_items:
        if item.type == "tool_call_item":
            print(f"  -> ACTION: {item.raw_item.name}({item.raw_item.arguments[:150]})")
        elif item.type == "tool_call_output_item":
            print(f"  <- RESULT: {str(item.output)[:200]}")

    print(f"\n[OK] FINAL ANSWER:\n  {result.final_output}")
    return result.final_output


# -- Entry point ---------------------------------------------------------------

if __name__ == "__main__":
    react_agent(
        f"Find the top 3 AI agent frameworks gaining traction in {CURRENT_YEAR}. "
        "For each, give one sentence on why it stands out. "
        "Then send a push notification with the summary."
    )
