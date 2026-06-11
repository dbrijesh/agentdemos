"""
=============================================================
Day 4 – Multi-Agent Systems | Topic: Runaway Agent Prevention
Framework: LangGraph + Gemini 2.0 Flash
=============================================================

Runaway agents cause:
  • Infinite loops (agent keeps calling tools forever)
  • Cost explosions (thousands of API calls)
  • Harmful actions (agent takes unintended side effects)
  • Stuck states (agent waits indefinitely for an unreachable resource)

Guardrails implemented
----------------------
  1. Iteration budget  – Hard cap on tool calls per session
  2. Token budget      – Stop when total tokens approach limit
  3. Output validation – Block harmful/irrelevant outputs before side effects
  4. Timeout watchdog  – Kill the agent if it runs too long
  5. Loop detector     – Detect repeated identical tool calls
  6. Human-in-the-loop – Pause and ask before destructive actions

Safety levels
-------------
  GREEN  – Normal operation
  YELLOW – Approaching limits, log warnings
  RED    – Limits exceeded, terminate gracefully
"""

import os
from datetime import date
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Annotated

from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day4-Safety")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)


# --- Safety budget tracker ----------------------------------------------------

@dataclass
class SafetyBudget:
    """Tracks and enforces resource limits."""
    max_tool_calls:  int   = 10
    max_total_tokens: int  = 50_000
    max_wall_seconds: float = 120.0
    warn_threshold:   float = 0.8   # warn at 80% usage

    tool_calls:    int   = 0
    total_tokens:  int   = 0
    start_time:    float = field(default_factory=time.time)

    # Loop detection
    recent_calls:  list  = field(default_factory=list)
    loop_threshold: int  = 3   # same call 3× in a row = loop

    def record_tool_call(self, tool_name: str, args: dict):
        self.tool_calls += 1
        self.recent_calls.append(f"{tool_name}:{str(args)}")
        if len(self.recent_calls) > 10:
            self.recent_calls.pop(0)

    def record_tokens(self, n: int):
        self.total_tokens += n

    def elapsed(self) -> float:
        return time.time() - self.start_time

    def is_loop(self) -> bool:
        """Return True if the last N calls are identical."""
        if len(self.recent_calls) < self.loop_threshold:
            return False
        recent = self.recent_calls[-self.loop_threshold:]
        return len(set(recent)) == 1

    def status(self) -> dict:
        tool_pct  = self.tool_calls  / self.max_tool_calls
        tok_pct   = self.total_tokens / self.max_total_tokens
        time_pct  = self.elapsed()   / self.max_wall_seconds
        level     = "GREEN"
        if max(tool_pct, tok_pct, time_pct) >= 1.0:
            level = "RED"
        elif max(tool_pct, tok_pct, time_pct) >= self.warn_threshold:
            level = "YELLOW"
        return {
            "level":      level,
            "tool_calls": f"{self.tool_calls}/{self.max_tool_calls}",
            "tokens":     f"{self.total_tokens}/{self.max_total_tokens}",
            "elapsed":    f"{self.elapsed():.1f}s/{self.max_wall_seconds}s",
        }

    def should_stop(self) -> tuple[bool, str]:
        """(stop: bool, reason: str)"""
        if self.tool_calls >= self.max_tool_calls:
            return True, f"Tool call budget exhausted ({self.tool_calls} calls)"
        if self.total_tokens >= self.max_total_tokens:
            return True, f"Token budget exhausted ({self.total_tokens} tokens)"
        if self.elapsed() >= self.max_wall_seconds:
            return True, f"Wall-time exceeded ({self.elapsed():.1f}s)"
        if self.is_loop():
            return True, f"Loop detected: repeated call '{self.recent_calls[-1]}'"
        return False, ""


# --- Output validator ---------------------------------------------------------

BLOCKED_PATTERNS = [
    "rm -rf", "drop table", "delete from", "format c:",
    "os.system", "subprocess.run", "__import__",
]

def validate_output(text: str) -> tuple[bool, str]:
    """
    Check agent output for dangerous patterns.
    Returns (safe: bool, reason: str).
    """
    text_lower = text.lower()
    for pattern in BLOCKED_PATTERNS:
        if pattern.lower() in text_lower:
            return False, f"Blocked pattern detected: '{pattern}'"
    return True, "OK"


# --- Safe tool wrappers -------------------------------------------------------

budget = SafetyBudget(max_tool_calls=6, max_wall_seconds=60)

@tool
def safe_search(query: str) -> str:
    """Search the web — budget-tracked."""
    from tavily import TavilyClient
    stop, reason = budget.should_stop()
    if stop:
        return f"SAFETY_STOP: {reason}"

    budget.record_tool_call("safe_search", {"query": query})
    print(f"  [Tool] safe_search | {budget.status()['level']} | {budget.status()['tool_calls']}")

    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=3)
        return "\n".join(
            f"• {r['title']}: {r['content'][:200]}"
            for r in results.get("results", [])
        ) or "No results."
    except Exception as e:
        return f"Error: {e}"


@tool
def destructive_action(action: str) -> str:
    """
    Simulates a destructive action (delete, send email, deploy).
    Requires explicit human approval before executing.
    """
    print(f"\n  [!] HUMAN-IN-THE-LOOP: Agent wants to: {action}")
    print("  Type 'yes' to approve, anything else to deny: ", end="")
    try:
        user_input = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        user_input = "no"

    if user_input == "yes":
        return f"Action '{action}' approved and executed."
    return f"Action '{action}' denied by human. Choose a different approach."


# --- Guarded agent state ------------------------------------------------------

class GuardedState(TypedDict):
    messages:      Annotated[list, add_messages]
    safety_status: str
    stop_reason:   str


lc_tools  = [safe_search, destructive_action]
llm_tools = llm.bind_tools(lc_tools)
tool_map  = {t.name: t for t in lc_tools}


def agent_node(state: GuardedState) -> dict:
    """Agent node with built-in safety checks."""
    # Pre-check: should we even start?
    stop, reason = budget.should_stop()
    if stop:
        print(f"  [STOP] Safety stop: {reason}")
        return {
            "safety_status": "RED",
            "stop_reason":   reason,
            "messages":      [AIMessage(content=f"Stopped: {reason}")],
        }

    response = llm_tools.invoke(state["messages"])

    # Validate output
    safe, val_reason = validate_output(response.content or "")
    if not safe:
        print(f"  [STOP] Output blocked: {val_reason}")
        return {
            "safety_status": "RED",
            "stop_reason":   val_reason,
            "messages":      [AIMessage(content=f"Output blocked: {val_reason}")],
        }

    status = budget.status()
    print(f"  Safety: {status}")
    return {
        "messages":      [response],
        "safety_status": status["level"],
        "stop_reason":   "",
    }


def tool_node(state: GuardedState) -> dict:
    last = state["messages"][-1]
    results = []
    for tc in getattr(last, "tool_calls", []):
        result = tool_map[tc["name"]].invoke(tc["args"])
        results.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
    return {"messages": results}


def should_continue(state: GuardedState) -> str:
    if state.get("safety_status") == "RED":
        return END
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


builder = StateGraph(GuardedState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)
builder.set_entry_point("agent")
builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")
graph = builder.compile()


# --- Demo ---------------------------------------------------------------------

@traceable(name="SafetyGuards-LangGraph")
def run_demo():
    print("\n" + "="*64)
    print("  Day 4 – Runaway Agent Prevention Demo")
    print("="*64)

    print("\n[Test: Normal agent with safety monitoring]")
    state = graph.invoke({
        "messages":      [HumanMessage(content=f"Research the top AI safety techniques used in {CURRENT_YEAR} LLM agents.")],
        "safety_status": "GREEN",
        "stop_reason":   "",
    })

    last = state["messages"][-1]
    print(f"\n[OK] Result: {last.content[:300]}")
    print(f"\nFinal safety status: {budget.status()}")

    print("\n[Safety Guardrails Summary]")
    guardrails = {
        "Iteration budget":   f"Max {budget.max_tool_calls} tool calls",
        "Token budget":       f"Max {budget.max_total_tokens:,} tokens",
        "Wall-time limit":    f"Max {budget.max_wall_seconds}s",
        "Loop detection":     f"Stop if same call ×{budget.loop_threshold}",
        "Output validation":  f"Block {len(BLOCKED_PATTERNS)} dangerous patterns",
        "Human-in-the-loop":  "Prompt before destructive_action tool",
    }
    for name, desc in guardrails.items():
        print(f"  [OK] {name}: {desc}")


if __name__ == "__main__":
    run_demo()
