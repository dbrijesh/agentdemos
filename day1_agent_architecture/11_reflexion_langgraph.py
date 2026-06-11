"""
=============================================================
Day 1 – Agent Architecture | Pattern: Reflexion
Framework: LangGraph  (Gemini 2.0 Flash via langchain-google-genai)
=============================================================

LangGraph State Machine for Reflexion

State
-----
  query         : original user query
  draft         : current best answer
  critique      : latest feedback from critic node
  score         : latest quality score (0-10)
  round         : current iteration number
  final_answer  : set when the loop exits

Graph
-----
  START -> generate -> critique ---> (score ≥ threshold?) -> END
                         | NO
                         v
                      revise ---> critique  (loop)

This graph makes the Reflexion loop a first-class, inspectable
structure. You can add persistence (checkpointer) to save state
between rounds, or stream individual node events for observability.
"""

import os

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
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-Reflexion")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

# -- LLM -----------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
)

lc_tools  = get_langchain_tools()
tool_map  = {t.name: t for t in lc_tools}
llm_tools = llm.bind_tools(lc_tools)

QUALITY_THRESHOLD = 8
MAX_ROUNDS        = 4


# -- State ---------------------------------------------------------------------

class ReflexionState(TypedDict):
    query:        str
    draft:        str
    critique:     str
    score:        int
    round:        int
    final_answer: str


# -- Critic schema -------------------------------------------------------------

class CritiqueOutput(BaseModel):
    score:    int = Field(description="Quality score 0-10")
    feedback: str = Field(description="Specific improvements needed")


# -- Helper: mini tool loop -----------------------------------------------------

def _run_with_tools(messages: list) -> str:
    for _ in range(4):
        resp = llm_tools.invoke(messages)
        if not (hasattr(resp, "tool_calls") and resp.tool_calls):
            return resp.content or "(empty)"
        messages.append(resp)
        for tc in resp.tool_calls:
            obs = tool_map[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))
    return "(hit tool loop limit)"


# -- Nodes ---------------------------------------------------------------------

def generate_node(state: ReflexionState) -> dict:
    print(f"\n[NODE: generate]  Round {state['round']}")
    draft = _run_with_tools([
        SystemMessage(content="You are a thorough writer. Research if needed, then write a complete answer."),
        HumanMessage(content=state["query"]),
    ])
    print(f"  Draft: {draft[:200]}")
    return {"draft": draft}


def critique_node(state: ReflexionState) -> dict:
    print(f"\n[NODE: critique]  Round {state['round']}")
    crit: CritiqueOutput = llm.with_structured_output(CritiqueOutput).invoke(
        f"Query: {state['query']}\n\nDraft:\n{state['draft']}\n\n"
        "Evaluate quality (score 0-10) and list specific improvements needed."
    )
    print(f"  Score: {crit.score}/10  Feedback: {crit.feedback[:200]}")
    return {"score": crit.score, "critique": crit.feedback}


def revise_node(state: ReflexionState) -> dict:
    print(f"\n[NODE: revise]  Round {state['round']}")
    revised = _run_with_tools([
        SystemMessage(content="You are a skilled editor. Use tools to fill gaps. Rewrite incorporating all feedback."),
        HumanMessage(content=(
            f"Query: {state['query']}\n\nCurrent draft:\n{state['draft']}\n\n"
            f"Feedback:\n{state['critique']}\n\nWrite an improved version."
        )),
    ])
    print(f"  Revised: {revised[:200]}")
    return {"draft": revised, "round": state["round"] + 1}


def accept_node(state: ReflexionState) -> dict:
    print(f"\n[NODE: accept]  Score {state['score']}/10 — finalising answer.")
    return {"final_answer": state["draft"]}


# -- Routing -------------------------------------------------------------------

def route_after_critique(state: ReflexionState) -> str:
    if state["score"] >= QUALITY_THRESHOLD or state["round"] >= MAX_ROUNDS:
        return "accept"
    return "revise"


# -- Build graph ---------------------------------------------------------------

builder = StateGraph(ReflexionState)
builder.add_node("generate", generate_node)
builder.add_node("critique", critique_node)
builder.add_node("revise",   revise_node)
builder.add_node("accept",   accept_node)

builder.set_entry_point("generate")
builder.add_edge("generate", "critique")
builder.add_conditional_edges("critique", route_after_critique, {
    "revise": "revise",
    "accept": "accept",
})
builder.add_edge("revise",  "critique")
builder.add_edge("accept",  END)

graph = builder.compile()


# --- Reflexion Agent ----------------------------------------------------------

@traceable(name="Reflexion-LangGraph")
def reflexion_agent(query: str) -> str:
    print(f"\n{'='*64}")
    print(f"  Reflexion Agent  |  LangGraph + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    state = graph.invoke({
        "query": query, "draft": "", "critique": "",
        "score": 0, "round": 1, "final_answer": "",
    })

    print(f"\n[OK] FINAL ANSWER (score {state['score']}/10):\n{state['final_answer']}")
    return state["final_answer"]


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    reflexion_agent(
        "Explain the concept of agent memory in AI systems: "
        "what it is, why it matters, and the difference between "
        "short-term and long-term memory. Aim for clarity and depth."
    )
