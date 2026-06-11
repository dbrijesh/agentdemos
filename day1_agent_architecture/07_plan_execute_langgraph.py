"""
=============================================================
Day 1 – Agent Architecture | Pattern: Plan-and-Execute
Framework: LangGraph  (Gemini 2.0 Flash via langchain-google-genai)
=============================================================

LangGraph State Machine
-----------------------
  State holds: query, plan (list), current_step index,
               step_results (list), and final_answer.

  Nodes
  -----
  plan_node       – LLM produces the step list
  execute_node    – Runs the current step (with tool loop)
  synthesize_node – Combines all results into a final answer

  Edges
  -----
  START -> plan -> execute ---> (more steps?) -> execute
                          +-> (done)        -> synthesize -> END

  This graph makes Plan-and-Execute fully inspectable; you can
  stream intermediate state at each node.

Tools
-----
  search_web        – Tavily real-time web search
  send_notification – Pushover push notification
"""

import json
import os
from typing import Annotated

from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from tools import get_langchain_tools

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-PlanExecute")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

# -- LLM -----------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)

lc_tools  = get_langchain_tools()
tool_map  = {t.name: t for t in lc_tools}
llm_tools = llm.bind_tools(lc_tools)


# -- State ---------------------------------------------------------------------

class PlanExecState(TypedDict):
    query:        str
    plan:         list[str]
    current_step: int
    step_results: list[str]
    final_answer: str


# -- Nodes ---------------------------------------------------------------------

class Plan(BaseModel):
    steps: list[str] = Field(description="Ordered steps to complete the task")


def plan_node(state: PlanExecState) -> dict:
    """Decompose the query into a step list."""
    print("\n[NODE: plan_node]")
    resp = llm.with_structured_output(Plan).invoke(
        f"Break this request into clear, ordered steps:\n{state['query']}"
    )
    print(f"  Plan: {resp.steps}")
    return {"plan": resp.steps, "current_step": 0, "step_results": []}


def execute_node(state: PlanExecState) -> dict:
    """Execute the current step with a mini tool loop."""
    step_idx  = state["current_step"]
    step_text = state["plan"][step_idx]
    print(f"\n[NODE: execute_node]  Step {step_idx+1}: {step_text}")

    context = "\n".join(
        f"Step {i+1}: {state['plan'][i]} -> {r}"
        for i, r in enumerate(state["step_results"])
    ) or "No prior steps."

    messages = [
        SystemMessage(content=f"Execute this step using tools if needed.\nContext:\n{context}"),
        HumanMessage(content=step_text),
    ]

    for _ in range(4):
        resp = llm_tools.invoke(messages)
        if not (hasattr(resp, "tool_calls") and resp.tool_calls):
            result = resp.content or "(no output)"
            break
        messages.append(resp)
        for tc in resp.tool_calls:
            observation = tool_map[tc["name"]].invoke(tc["args"])
            print(f"    -> {tc['name']}: {str(observation)[:200]}")
            messages.append(ToolMessage(content=str(observation), tool_call_id=tc["id"]))
    else:
        result = "(step hit iteration limit)"

    print(f"  Result: {result[:200]}")
    new_results = state["step_results"] + [result]
    return {"step_results": new_results, "current_step": step_idx + 1}


def synthesize_node(state: PlanExecState) -> dict:
    """Combine all step results into the final answer."""
    print("\n[NODE: synthesize_node]")
    log = "\n\n".join(
        f"Step {i+1}: {s}\nResult: {r}"
        for i, (s, r) in enumerate(zip(state["plan"], state["step_results"]))
    )
    resp = llm.invoke(
        f"Original request: {state['query']}\n\nExecution log:\n{log}\n\n"
        "Write a concise, well-structured final answer."
    )
    answer = resp.content
    print(f"  Answer: {answer[:300]}")
    return {"final_answer": answer}


# -- Routing -------------------------------------------------------------------

def route_after_execute(state: PlanExecState) -> str:
    if state["current_step"] < len(state["plan"]):
        return "execute"
    return "synthesize"


# -- Build graph ---------------------------------------------------------------

builder = StateGraph(PlanExecState)
builder.add_node("plan",       plan_node)
builder.add_node("execute",    execute_node)
builder.add_node("synthesize", synthesize_node)

builder.set_entry_point("plan")
builder.add_edge("plan", "execute")
builder.add_conditional_edges("execute", route_after_execute, {
    "execute":   "execute",
    "synthesize": "synthesize",
})
builder.add_edge("synthesize", END)

graph = builder.compile()


# --- Plan-and-Execute Agent ---------------------------------------------------

@traceable(name="PlanExecute-LangGraph")
def plan_execute_agent(query: str) -> str:
    print(f"\n{'='*64}")
    print(f"  Plan-and-Execute  |  LangGraph + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    state = graph.invoke({
        "query": query,
        "plan": [], "current_step": 0,
        "step_results": [], "final_answer": "",
    })

    print(f"\n[OK] FINAL ANSWER:\n{state['final_answer']}")
    return state["final_answer"]


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    plan_execute_agent(
        "Research the key differences between ReAct, Plan-and-Execute, and Reflexion "
        "agent patterns. For each, find a real-world use case where it excels. "
        "Conclude with a recommendation and send a push notification with it."
    )
