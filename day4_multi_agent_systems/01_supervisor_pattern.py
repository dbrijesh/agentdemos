"""
=============================================================
Day 4 – Multi-Agent Systems | Topic: Supervisor Pattern
Framework: LangGraph + Gemini 2.0 Flash
=============================================================

The Supervisor pattern is the most practical multi-agent topology.
One Supervisor agent decides WHICH specialised worker to call next,
based on the task at hand. Workers report back and the supervisor
decides whether to call another worker or produce a final answer.

Architecture
------------
  User -> Supervisor -> routes to -> [Researcher | Analyst | Writer]
                ↑                              |
                +------------------------------+
                         worker result

Workers
-------
  Researcher – web search, fact gathering (has Tavily tool)
  Analyst    – data analysis, comparisons, calculations (no tools)
  Writer     – formats and polishes the final output (no tools)

LangGraph implementation
------------------------
  State: messages list (add_messages reducer)
  Nodes: supervisor, researcher, analyst, writer
  Edges: conditional from supervisor based on routing decision

The supervisor returns a JSON { "next": "researcher"|"analyst"|"writer"|"FINISH" }
"""

import json
import os
from datetime import date
from typing import Annotated, Literal

from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import HumanMessage, SystemMessage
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
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day4-Supervisor")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)

# -- Worker tools --------------------------------------------------------------

@tool
def web_search(query: str) -> str:
    """Search the web using Tavily."""
    from tavily import TavilyClient
    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=4)
        return "\n\n".join(
            f"[{i+1}] {r['title']}\n{r['content'][:400]}"
            for i, r in enumerate(results.get("results", []))
        ) or "No results."
    except Exception as e:
        return f"Search error: {e}"

researcher_llm = llm.bind_tools([web_search])
tool_map       = {"web_search": web_search}


# -- State ---------------------------------------------------------------------

class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
    next_worker: str


WORKERS = ["researcher", "analyst", "writer"]

SUPERVISOR_PROMPT = f"""You are a supervisor managing a team of specialists:
  - researcher: Finds facts and current information using web search
  - analyst:    Analyses, compares, and synthesises information
  - writer:     Formats and polishes content for final delivery

Given the conversation, decide which specialist to call next.
Return JSON: {{"next": "<worker_name_or_FINISH>"}}

Workers: {', '.join(WORKERS)}
Use FINISH when the task is complete and a final answer is ready."""


# -- Nodes ---------------------------------------------------------------------

def supervisor_node(state: SupervisorState) -> dict:
    """Decide which worker to call next."""
    response = llm.invoke(
        [SystemMessage(content=SUPERVISOR_PROMPT)] + state["messages"]
    )
    raw = response.content
    # Extract JSON from response
    try:
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        data  = json.loads(raw[start:end])
        next_worker = data.get("next", "FINISH")
    except Exception:
        next_worker = "FINISH"

    print(f"\n[SUPERVISOR] -> routing to: {next_worker}")
    return {"next_worker": next_worker}


def researcher_node(state: SupervisorState) -> dict:
    """Research agent: gathers facts using web search."""
    print("[RESEARCHER] working...")
    from langchain_core.messages import ToolMessage, AIMessage

    messages = [
        SystemMessage(content="You are a researcher. Find relevant facts and information using web search."),
        *state["messages"],
    ]
    response = researcher_llm.invoke(messages)

    tool_results = []
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            result = tool_map[tc["name"]].invoke(tc["args"])
            tool_results.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"])
            )
        # Follow-up call with observations
        final = llm.invoke(messages + [response] + tool_results)
        return {"messages": [response] + tool_results + [HumanMessage(content=f"Researcher: {final.content}")]}

    return {"messages": [HumanMessage(content=f"Researcher: {response.content}")]}


def analyst_node(state: SupervisorState) -> dict:
    """Analyst agent: synthesises and compares information."""
    print("[ANALYST] working...")
    response = llm.invoke([
        SystemMessage(content=(
            "You are an analyst. Analyse the information gathered, "
            "draw comparisons, identify patterns, and provide insights."
        )),
        *state["messages"],
    ])
    return {"messages": [HumanMessage(content=f"Analyst: {response.content}")]}


def writer_node(state: SupervisorState) -> dict:
    """Writer agent: formats and polishes the final output."""
    print("[WRITER] working...")
    response = llm.invoke([
        SystemMessage(content=(
            "You are a technical writer. Take the research and analysis above "
            "and produce a clear, well-structured final answer."
        )),
        *state["messages"],
    ])
    return {"messages": [HumanMessage(content=f"Final Answer: {response.content}")]}


# -- Routing -------------------------------------------------------------------

def route_supervisor(state: SupervisorState) -> str:
    nw = state.get("next_worker", "FINISH")
    return nw if nw in WORKERS else END


# -- Build graph ---------------------------------------------------------------

builder = StateGraph(SupervisorState)
builder.add_node("supervisor", supervisor_node)
builder.add_node("researcher", researcher_node)
builder.add_node("analyst",    analyst_node)
builder.add_node("writer",     writer_node)

builder.set_entry_point("supervisor")
builder.add_conditional_edges("supervisor", route_supervisor, {
    "researcher": "researcher",
    "analyst":    "analyst",
    "writer":     "writer",
    END:          END,
})

for worker in WORKERS:
    builder.add_edge(worker, "supervisor")

graph = builder.compile()


# --- Multi-Agent Run ----------------------------------------------------------

@traceable(name="Supervisor-LangGraph")
def run_supervisor(query: str, max_steps: int = 8) -> str:
    print(f"\n{'='*64}")
    print(f"  Supervisor Pattern  |  LangGraph + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    state = graph.invoke(
        {"messages": [HumanMessage(content=query)], "next_worker": ""},
        {"recursion_limit": max_steps * 2},
    )

    # Find the last "Final Answer" message
    for msg in reversed(state["messages"]):
        if hasattr(msg, "content") and "Final Answer:" in msg.content:
            answer = msg.content.replace("Final Answer:", "").strip()
            print(f"\n[OK] FINAL ANSWER:\n{answer}")
            return answer

    last = state["messages"][-1].content
    print(f"\n[OK] RESULT:\n{last}")
    return last


if __name__ == "__main__":
    run_supervisor(
        f"Research the top 3 LLM providers for enterprise use in {CURRENT_YEAR}. "
        "Compare them on: pricing, context window, tool support, and data privacy. "
        "Write a concise executive summary."
    )
