"""
=============================================================
Day 3 – Tool & MCP Design | Topic: Tool Design Basics
Framework: LangChain + Gemini 2.0 Flash
=============================================================

Good tool design is the single biggest lever for improving agent reliability.
Poorly named, poorly described tools lead to:
  • Wrong tool selection
  • Incorrect argument values
  • Unhelpful error messages that confuse the LLM

This file contrasts BAD and GOOD tool designs side-by-side,
then runs an agent with the well-designed tools.

Tool design checklist
---------------------
  [OK] Verb-noun name (search_news, create_ticket, send_email)
  [OK] One-sentence description explaining WHAT and WHEN to use it
  [OK] Typed, named parameters with descriptions
  [OK] Sensible defaults for optional parameters
  [OK] Returns a plain string the LLM can read
  [OK] Never raises exceptions — returns error strings
  [OK] Idempotent or explicitly documented side effects
  [OK] No secrets or credentials in parameters
"""

import os
import time
from functools import wraps

import requests
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)


# --- BAD tool examples (for illustration only) --------------------------------

# [FAIL] Bad: vague name, no description, ambiguous params
# def process(data, mode=None): ...

# [FAIL] Bad: returns raw JSON the LLM struggles to parse
# def get_info(q): return {"results": [...], "meta": {...}}

# [FAIL] Bad: raises exceptions (breaks the agent loop)
# def risky_tool(url): return requests.get(url).json()  # can raise


# --- GOOD tool designs --------------------------------------------------------

def _safe_request(url: str, params: dict | None = None, timeout: int = 10) -> dict | str:
    """Shared safe HTTP GET helper that never raises."""
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.Timeout:
        return "Error: request timed out after 10 seconds"
    except requests.exceptions.ConnectionError:
        return "Error: unable to connect to the server"
    except requests.exceptions.HTTPError as e:
        return f"Error: HTTP {e.response.status_code} — {e.response.reason}"
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


@tool
def search_recent_news(query: str, days_back: int = 7, max_results: int = 5) -> str:
    """
    Search for recent news articles published in the last N days.
    Use this to find current events, announcements, or breaking news.
    Returns article titles and summaries, not full content.

    Args:
        query:       Topic or keywords to search for.
        days_back:   How many days back to search (default 7).
        max_results: Maximum number of articles to return (default 5, max 10).
    """
    from tavily import TavilyClient
    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=min(max_results, 10),
                                search_depth="basic")
        articles = results.get("results", [])
        if not articles:
            return f"No recent news found for '{query}' in the last {days_back} days."
        formatted = "\n\n".join(
            f"[{i+1}] {a['title']}\n{a['content'][:300]}"
            for i, a in enumerate(articles)
        )
        return f"Recent news about '{query}':\n\n{formatted}"
    except Exception as e:
        return f"Error searching news: {e}"


@tool
def get_current_weather(city: str, units: str = "celsius") -> str:
    """
    Get the current weather for a city.
    Use this when the user asks about weather conditions, temperature, or forecasts.

    Args:
        city:  City name (e.g., 'London', 'Mumbai', 'New York').
        units: Temperature units — 'celsius' or 'fahrenheit' (default celsius).
    """
    # Using Open-Meteo (free, no key required) via geocoding
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo     = _safe_request(geo_url, {"name": city, "count": 1})

    if isinstance(geo, str):   # error string
        return geo
    results = geo.get("results", [])
    if not results:
        return f"Error: City '{city}' not found."

    loc     = results[0]
    unit_param = "celsius" if units.lower() == "celsius" else "fahrenheit"
    wx_url  = "https://api.open-meteo.com/v1/forecast"
    wx      = _safe_request(wx_url, {
        "latitude":       loc["latitude"],
        "longitude":      loc["longitude"],
        "current_weather": True,
        "temperature_unit": unit_param,
    })
    if isinstance(wx, str):
        return wx

    cw   = wx.get("current_weather", {})
    temp = cw.get("temperature", "N/A")
    code = cw.get("weathercode", "N/A")
    unit_sym = "°C" if unit_param == "celsius" else "°F"
    return (
        f"Current weather in {loc['name']}, {loc.get('country', '')}:\n"
        f"  Temperature: {temp}{unit_sym}\n"
        f"  Conditions: WMO code {code}\n"
        f"  Coordinates: {loc['latitude']}°N, {loc['longitude']}°E"
    )


@tool
def calculate_expression(expression: str) -> str:
    """
    Safely evaluate a mathematical expression and return the result.
    Use for arithmetic, percentages, currency conversions, or any calculation.
    Supports: +, -, *, /, **, %, sqrt(), round(), abs(), min(), max().

    Args:
        expression: Mathematical expression as a string, e.g. '(100 * 1.18) / 12'
    """
    import math
    safe_globals = {
        "__builtins__": {},
        "sqrt":  math.sqrt,
        "round": round,
        "abs":   abs,
        "min":   min,
        "max":   max,
        "pi":    math.pi,
        "e":     math.e,
    }
    try:
        result = eval(expression, safe_globals)  # noqa: S307
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


# --- Agent with well-designed tools -------------------------------------------

tools = [search_recent_news, get_current_weather, calculate_expression]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Use tools when you need current information or calculations."),
    ("human",      "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent    = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=5)


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 3 – Tool Design Basics Demo")
    print("="*64)

    queries = [
        "What's the latest news about AI agents?",
        "If a project costs $45,000 and I want a 15% profit margin, what should I charge?",
        "What's the weather like in Mumbai right now?",
    ]

    for q in queries:
        print(f"\n{'-'*50}")
        print(f"> {q}")
        result = executor.invoke({"input": q})
        print(f"\n[OK] {result['output'][:300]}")


if __name__ == "__main__":
    run_demo()
