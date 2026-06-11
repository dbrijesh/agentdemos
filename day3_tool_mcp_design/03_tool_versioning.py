"""
=============================================================
Day 3 – Tool & MCP Design | Topic: Tool Versioning
Framework: LangChain + Gemini 2.0 Flash
=============================================================

In production, tools evolve: parameters change, new versions ship,
old versions need to run in parallel for A/B testing.

This file demonstrates:
  1. Semantic versioning for tools (v1 -> v2)
  2. Version registry for managing multiple versions
  3. Deprecation warnings with graceful migration
  4. A/B testing between tool versions
  5. Backwards-compatible parameter evolution

Versioning rules
----------------
  MAJOR (v1 -> v2): Breaking change (rename param, remove feature)
  MINOR (v1.0 -> v1.1): New optional param, backward-compatible
  PATCH (v1.0.0 -> v1.0.1): Bug fix, no interface change

When to version a tool
-----------------------
  • Adding a required parameter  -> MAJOR
  • Renaming a parameter         -> MAJOR (add alias in transition)
  • Changing return format       -> MAJOR
  • Adding an optional parameter -> MINOR
  • Fixing a bug in logic        -> PATCH
"""

import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()
CURRENT_YEAR = date.today().year

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)


# --- Tool version metadata ----------------------------------------------------

@dataclass
class ToolVersion:
    name:       str
    version:    str
    description: str
    deprecated: bool = False
    successor:  str  = ""
    deprecated_on: str = ""
    call_count: int  = 0

    def record_call(self):
        self.call_count += 1


# --- Version registry ---------------------------------------------------------

class ToolRegistry:
    """Central registry for all tool versions."""

    def __init__(self):
        self._registry: dict[str, dict[str, ToolVersion]] = {}

    def register(self, meta: ToolVersion, fn: Callable) -> StructuredTool:
        """Register a tool version and return a LangChain StructuredTool."""
        key = f"{meta.name}_{meta.version.replace('.', '_')}"
        if meta.name not in self._registry:
            self._registry[meta.name] = {}
        self._registry[meta.name][meta.version] = meta
        return fn

    def get_latest(self, name: str) -> str | None:
        """Return the latest non-deprecated version string."""
        versions = self._registry.get(name, {})
        active   = [v for v, m in versions.items() if not m.deprecated]
        return max(active, key=lambda v: [int(x) for x in v.split(".")]) if active else None

    def report(self):
        for name, versions in self._registry.items():
            print(f"\n  Tool: {name}")
            for ver, meta in sorted(versions.items()):
                status = "[!] DEPRECATED" if meta.deprecated else "[OK] active"
                print(f"    v{ver} [{status}] calls: {meta.call_count}")
                if meta.deprecated:
                    print(f"       -> Migrate to: {meta.successor}")


registry = ToolRegistry()


# --- search_web v1 (original) -------------------------------------------------

class SearchV1Input(BaseModel):
    query: str = Field(description="Search query")

def _search_v1(query: str) -> str:
    """v1: Basic search, returns raw text."""
    from tavily import TavilyClient
    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=3)
        return str(results.get("results", []))   # raw list — not great for LLM
    except Exception as e:
        return f"Error: {e}"

search_v1_meta = ToolVersion(
    name="search_web", version="1.0",
    description="[DEPRECATED: use v2] Basic web search",
    deprecated=True, successor="search_web_v2",
    deprecated_on="2025-03-01",
)

search_v1 = StructuredTool.from_function(
    func=_search_v1,
    name="search_web_v1",
    description="[DEPRECATED] Basic search. Use search_web_v2 instead.",
    args_schema=SearchV1Input,
)
registry.register(search_v1_meta, _search_v1)


# --- search_web v2 (improved) -------------------------------------------------

class SearchV2Input(BaseModel):
    query:       str = Field(description="Search query")
    max_results: int = Field(default=3, description="Max results (1-10)")
    search_type: str = Field(default="general", description="'general', 'news', or 'academic'")

def _search_v2(query: str, max_results: int = 3, search_type: str = "general") -> str:
    """v2: Formatted output, configurable result count and search type."""
    from tavily import TavilyClient
    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(
            query,
            max_results=min(max_results, 10),
            topic=search_type if search_type in ("general", "news") else "general",
        )
        articles = results.get("results", [])
        if not articles:
            return f"No {search_type} results for '{query}'."
        return "\n\n".join(
            f"[{i+1}] {r['title']}\nURL: {r.get('url','')}\n{r['content'][:400]}"
            for i, r in enumerate(articles)
        )
    except Exception as e:
        return f"Error: {e}"

search_v2_meta = ToolVersion(
    name="search_web", version="2.0",
    description="Formatted web search with type selection",
)

search_v2 = StructuredTool.from_function(
    func=_search_v2,
    name="search_web",
    description=(
        "Search the web for current information. Supports 'general' and 'news' search types. "
        "Returns formatted results with titles and content."
    ),
    args_schema=SearchV2Input,
)
registry.register(search_v2_meta, _search_v2)


# --- A/B testing framework ----------------------------------------------------

@dataclass
class ABTestResult:
    version_a_time: float = 0.0
    version_b_time: float = 0.0
    calls: int = 0


def ab_test_tools(query: str, tool_a: Callable, tool_b: Callable,
                  label_a: str = "v1", label_b: str = "v2") -> dict:
    """Compare two tool versions on the same query."""
    results = {}

    # Run version A
    t0 = time.perf_counter()
    out_a = tool_a(query)
    results[label_a] = {
        "output":  str(out_a)[:300],
        "latency": round(time.perf_counter() - t0, 3),
        "length":  len(str(out_a)),
    }

    # Run version B
    t0 = time.perf_counter()
    out_b = tool_b(query)
    results[label_b] = {
        "output":  str(out_b)[:300],
        "latency": round(time.perf_counter() - t0, 3),
        "length":  len(str(out_b)),
    }

    return results


# --- Agent using v2 tools -----------------------------------------------------

tools  = [search_v2]
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant using the latest v2 tool APIs."),
    ("human",      "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])
agent    = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=4)


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 3 – Tool Versioning Demo")
    print("="*64)

    print("\n[Tool Registry]")
    registry.report()

    print("\n[A/B Test: v1 (raw) vs v2 (formatted)]")
    query   = f"LangGraph multi-agent {CURRENT_YEAR}"
    ab_res  = ab_test_tools(query, _search_v1, _search_v2, "v1_raw", "v2_formatted")

    for version, data in ab_res.items():
        print(f"\n  {version}:")
        print(f"    Latency: {data['latency']}s")
        print(f"    Output length: {data['length']} chars")
        print(f"    Preview: {data['output'][:200]}")

    print("\n[Agent using v2 tools]")
    result = executor.invoke({"input": "Find the latest news about AI agent frameworks."})
    print(f"  -> {result['output'][:300]}")


if __name__ == "__main__":
    run_demo()
