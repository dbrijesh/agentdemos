"""
=============================================================
Day 1 – Agent Architecture | Pattern: ReAct
Framework: LangGraph  (Gemini 2.0 Flash via langchain-google-genai)
=============================================================

LangGraph models the ReAct loop as an explicit state machine (graph).
This makes the control flow visible and customisable.

Graph topology
--------------

  +----------------------------------------------------+
  |                    StateGraph                      |
  |                                                    |
  |   START ---> [llm_node] ---> should_continue?        |
  |                  ▲              |                  |
  |                  |          tool_calls?            |
  |                  |           yes |  no             |
  |                  |               v   v             |
  |          [tool_node] ◄---------yes  END            |
  +----------------------------------------------------+

State
-----
  messages : list of BaseMessage objects (grows with each step)

Nodes
-----
  llm_node   – calls Gemini; may produce tool_calls in AIMessage
  tool_node  – executes all tool_calls; appends ToolMessage(s)

Edges
-----
  conditional: after llm_node, go to tool_node if tool_calls else END

Tools
-----
  search_web        – Tavily real-time web search
  send_notification – Pushover push notification
"""

import os
from datetime import date
from typing import Annotated

from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from tools import get_langchain_tools

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-ReAct")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

# -- LLM + tools ---------------------------------------------------------------
lc_tools = get_langchain_tools()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
).bind_tools(lc_tools)

tool_map = {t.name: t for t in lc_tools}

SYSTEM = (
    f"Today's date is {date.today().strftime('%B %d, %Y')}. "
    "You are a research assistant with live internet access via the search_web tool. "
    "Your training data ends in early 2024, so anything after that MUST be looked up. "
    "RULE: call search_web immediately for any question about news, recent releases, "
    "current state of a project, or anything that may have changed — do NOT answer "
    "from memory for such questions. Never claim you cannot search; you have "
    "search_web available right now.\n\n"
    "Tools:\n"
    "  - search_web: live Tavily web search\n"
    "  - send_notification: send a Pushover push notification\n"
)


def _extract_text(content) -> str:
    """Handle both plain string and list-of-blocks content formats."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


# -- State definition ----------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # messages accumulate via add_messages


# -- Nodes ---------------------------------------------------------------------

def llm_node(state: AgentState) -> dict:
    """Call the LLM with current messages. May produce tool_calls."""
    messages = [SystemMessage(content=SYSTEM)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def tool_node(state: AgentState) -> dict:
    """Execute every tool_call in the last AIMessage."""
    last_msg = state["messages"][-1]
    tool_messages = []

    for tc in last_msg.tool_calls:
        fn   = tc["name"]
        args = tc["args"]
        print(f"  -> TOOL: {fn}({args})")

        result = tool_map[fn].invoke(args)
        print(f"  <- RESULT: {str(result)[:300]}")

        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=tc["id"])
        )

    return {"messages": tool_messages}


# -- Conditional edge ----------------------------------------------------------

def should_continue(state: AgentState) -> str:
    """Route to tool_node if the LLM made tool_calls, else END."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


# -- Build graph ---------------------------------------------------------------

builder = StateGraph(AgentState)
builder.add_node("llm",   llm_node)
builder.add_node("tools", tool_node)

builder.set_entry_point("llm")
builder.add_conditional_edges("llm", should_continue, {"tools": "tools", END: END})
builder.add_edge("tools", "llm")   # after tool execution, think again

graph = builder.compile()


# --- ReAct Agent --------------------------------------------------------------

@traceable(name="ReAct-LangGraph")
def react_agent(query: str) -> str:
    """Run the LangGraph ReAct state machine."""
    print(f"\n{'='*64}")
    print(f"  ReAct Agent  |  LangGraph + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}\n")

    initial_state = {"messages": [HumanMessage(content=query)]}
    final_state   = graph.invoke(initial_state)

    answer = _extract_text(final_state["messages"][-1].content)
    print(f"\n[OK] FINAL ANSWER:\n  {answer}")
    return answer


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    react_agent(
        f"Search for the current state of LangGraph in production systems in {CURRENT_YEAR}. "
        "Give a 2-sentence summary and then send a push notification with your key finding."
    )
