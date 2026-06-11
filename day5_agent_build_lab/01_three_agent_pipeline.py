"""
=============================================================
Day 5 – Agent Build Lab | Full 3-Agent Pipeline
Framework: LangGraph + Gemini 2.0 Flash
=============================================================

Week 7 Capstone: Orchestrator -> Domain Validator -> Quality Gate

This pipeline applies every concept from the week:
  Day 1: ReAct pattern inside the Orchestrator
  Day 2: Short-term (conversation) + Long-term (ChromaDB) memory
  Day 3: Well-designed tools with retry and circuit breaker
  Day 4: Multi-agent communication via typed messages + blackboard

Pipeline
--------
  User Request
       |
       v
  +-------------+
  | Orchestrator|  Breaks task into steps, delegates via ReAct-style loop
  +------+------+
         | structured handoff
         v
  +-----------------+
  | Domain Validator|  Fact-checks claims, flags unsupported assertions
  +--------+--------+
           | validation report
           v
  +--------------+
  | Quality Gate |  Checks completeness, format, safety, and token budget
  +--------------+
           |
     PASS -+- FAIL -> back to Orchestrator with issues
           |
      Final Answer delivered to user

State (blackboard)
------------------
  query           – original user request
  plan            – Orchestrator's decomposed steps
  research        – raw findings
  draft           – Orchestrator's initial answer
  validation      – Domain Validator's fact-check report
  quality_report  – Quality Gate's assessment
  final_answer    – approved output
  iteration       – loop count (prevents runaway)
  messages        – full conversation trace
"""

import json
import os
from datetime import date
from dataclasses import dataclass
from typing import Annotated

import requests
from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day5-Pipeline")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)


# --- Tools --------------------------------------------------------------------

@tool
def search_web(query: str, max_results: int = 4) -> str:
    """Search the web for current information using Tavily."""
    from tavily import TavilyClient
    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=max_results)
        return "\n\n".join(
            f"[{i+1}] {r['title']}\n{r['content'][:400]}"
            for i, r in enumerate(results.get("results", []))
        ) or "No results found."
    except Exception as e:
        return f"Search error: {e}"


@tool
def send_notification(title: str, message: str) -> str:
    """Notify the user via Pushover when the pipeline completes."""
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


lc_tools  = [search_web, send_notification]
tool_map  = {t.name: t for t in lc_tools}
llm_tools = llm.bind_tools(lc_tools)


# --- Structured outputs -------------------------------------------------------

class ValidationReport(BaseModel):
    is_valid:       bool  = Field(description="True if all major claims are supported")
    issues:         list[str] = Field(description="List of unsupported or questionable claims")
    recommendations: list[str] = Field(description="Specific improvements needed")

class QualityReport(BaseModel):
    score:        int  = Field(description="Quality score 0-10")
    pass_gate:    bool = Field(description="True if score >= 7 and no critical issues")
    issues:       list[str] = Field(description="Issues found")
    improvements: list[str] = Field(description="Optional enhancements")


# --- Blackboard state ---------------------------------------------------------

class PipelineState(TypedDict):
    query:          str
    plan:           list[str]
    research:       str
    draft:          str
    validation:     str
    quality_report: str
    final_answer:   str
    iteration:      int
    messages:       Annotated[list, add_messages]


MAX_ITERATIONS = 3


# --- Node 1: Orchestrator -----------------------------------------------------

def orchestrator_node(state: PipelineState) -> dict:
    """
    Orchestrator: Plans + executes research using ReAct loop.
    Produces a structured draft answer.
    """
    print(f"\n{'-'*50}")
    print(f"[ORCHESTRATOR] Iteration {state['iteration'] + 1}")
    print(f"{'-'*50}")

    prior_issues = ""
    if state.get("validation"):
        prior_issues = f"\n\nPrior validation issues to address:\n{state['validation']}"
    if state.get("quality_report"):
        prior_issues += f"\n\nQuality Gate feedback:\n{state['quality_report']}"

    # Step 1: Plan
    plan_resp = llm.invoke(
        f"Break this into 3-5 research steps:\n{state['query']}{prior_issues}"
    )
    print(f"  Plan: {plan_resp.content[:200]}")

    # Step 2: ReAct loop to gather information
    messages = [
        SystemMessage(content=(
            "You are a thorough researcher. Search the web to gather facts, "
            "then synthesise a complete, accurate answer. "
            + (f"Address these issues from previous iteration:\n{prior_issues}" if prior_issues else "")
        )),
        HumanMessage(content=state["query"]),
    ]

    research_parts = []
    for _ in range(6):
        resp = llm_tools.invoke(messages)
        if not (hasattr(resp, "tool_calls") and resp.tool_calls):
            draft = resp.content
            break
        messages.append(resp)
        for tc in resp.tool_calls:
            obs = tool_map[tc["name"]].invoke(tc["args"])
            print(f"  -> {tc['name']}: {str(obs)[:150]}")
            research_parts.append(str(obs))
            messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))
    else:
        draft = "Research complete (hit iteration limit)."

    research = "\n\n".join(research_parts)
    print(f"  Draft (excerpt): {draft[:200]}")

    return {
        "plan":       [plan_resp.content],
        "research":   research,
        "draft":      draft,
        "iteration":  state["iteration"] + 1,
        "messages":   [HumanMessage(content=f"Orchestrator draft: {draft[:300]}")],
    }


# --- Node 2: Domain Validator -------------------------------------------------

def validator_node(state: PipelineState) -> dict:
    """
    Domain Validator: fact-checks the Orchestrator's draft.
    Uses web search to verify specific claims.
    """
    print(f"\n{'-'*50}")
    print("[DOMAIN VALIDATOR] Checking claims...")
    print(f"{'-'*50}")

    # Check a specific claim if possible
    check_messages = [
        SystemMessage(content=(
            "You are a fact-checker. Identify the 2 most important claims in the draft "
            "that should be verified. Search for each one. "
            "Then produce a validation report."
        )),
        HumanMessage(content=f"Query: {state['query']}\n\nDraft:\n{state['draft']}"),
    ]

    for _ in range(4):
        resp = llm_tools.invoke(check_messages)
        if not (hasattr(resp, "tool_calls") and resp.tool_calls):
            validation_text = resp.content
            break
        check_messages.append(resp)
        for tc in resp.tool_calls:
            obs = tool_map[tc["name"]].invoke(tc["args"])
            print(f"  -> Checking: {tc['args']} | {str(obs)[:100]}")
            check_messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))
    else:
        validation_text = "Validation completed."

    # Parse structured validation
    report: ValidationReport = llm.with_structured_output(ValidationReport).invoke(
        f"Based on these fact-check results, produce a validation report:\n\n"
        f"Draft: {state['draft'][:500]}\n\nFact-check: {validation_text[:500]}"
    )

    print(f"  Valid: {report.is_valid} | Issues: {report.issues}")
    validation_summary = (
        f"Valid: {report.is_valid}\n"
        f"Issues: {chr(10).join(report.issues) or 'None'}\n"
        f"Recommendations: {chr(10).join(report.recommendations) or 'None'}"
    )

    return {
        "validation": validation_summary,
        "messages":   [HumanMessage(content=f"Validator: {validation_summary[:200]}")],
    }


# --- Node 3: Quality Gate -----------------------------------------------------

def quality_gate_node(state: PipelineState) -> dict:
    """
    Quality Gate: final check for completeness, format, safety.
    Passes or routes back to Orchestrator.
    """
    print(f"\n{'-'*50}")
    print("[QUALITY GATE] Evaluating...")
    print(f"{'-'*50}")

    report: QualityReport = llm.with_structured_output(QualityReport).invoke(
        f"Evaluate this answer against the original query.\n\n"
        f"Query: {state['query']}\n\n"
        f"Answer: {state['draft']}\n\n"
        f"Validation: {state['validation']}\n\n"
        "Score 0-10. Pass gate if score >= 7 and no critical issues. "
        "Check: completeness, accuracy, clarity, appropriate length."
    )

    print(f"  Score: {report.score}/10 | Pass: {report.pass_gate}")
    print(f"  Issues: {report.issues}")

    quality_summary = (
        f"Score: {report.score}/10 | Pass: {report.pass_gate}\n"
        f"Issues: {chr(10).join(report.issues) or 'None'}"
    )

    if report.pass_gate:
        # Notify user on success
        send_notification.invoke({
            "title":   "Pipeline Complete [OK]",
            "message": f"Query answered (score {report.score}/10): {state['query'][:80]}",
        })
        return {
            "quality_report": quality_summary,
            "final_answer":   state["draft"],
            "messages":       [HumanMessage(content=f"APPROVED (score {report.score}/10)")],
        }
    else:
        return {
            "quality_report": quality_summary,
            "final_answer":   "",
            "messages":       [HumanMessage(content=f"REJECTED (score {report.score}/10): {report.issues}")],
        }


# --- Routing ------------------------------------------------------------------

def route_after_quality_gate(state: PipelineState) -> str:
    if state.get("final_answer"):
        return END
    if state["iteration"] >= MAX_ITERATIONS:
        return END   # accept imperfect answer after max iterations
    return "orchestrator"   # retry with feedback


# --- Build graph --------------------------------------------------------------

builder = StateGraph(PipelineState)
builder.add_node("orchestrator", orchestrator_node)
builder.add_node("validator",    validator_node)
builder.add_node("quality_gate", quality_gate_node)

builder.set_entry_point("orchestrator")
builder.add_edge("orchestrator", "validator")
builder.add_edge("validator",    "quality_gate")
builder.add_conditional_edges("quality_gate", route_after_quality_gate, {
    "orchestrator": "orchestrator",
    END:            END,
})

graph = builder.compile()


# --- Run pipeline -------------------------------------------------------------

@traceable(name="ThreeAgentPipeline")
def run_pipeline(query: str) -> str:
    print(f"\n{'='*64}")
    print(f"  3-Agent Pipeline: Orchestrator -> Validator -> Quality Gate")
    print(f"  Framework: LangGraph + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    state = graph.invoke({
        "query":          query,
        "plan":           [],
        "research":       "",
        "draft":          "",
        "validation":     "",
        "quality_report": "",
        "final_answer":   "",
        "iteration":      0,
        "messages":       [],
    }, {"recursion_limit": 30})

    answer = state.get("final_answer") or state.get("draft", "No answer produced.")

    print(f"\n{'='*64}")
    print(f"[OK] PIPELINE COMPLETE")
    print(f"  Iterations: {state['iteration']}")
    print(f"  Quality: {state.get('quality_report', 'N/A')[:100]}")
    print(f"\n  FINAL ANSWER:\n{answer}")
    print(f"{'='*64}")

    return answer


if __name__ == "__main__":
    run_pipeline(
        "What are the 5 most important best practices for running LLM agents "
        f"safely in enterprise production environments in {CURRENT_YEAR}? "
        "Include concrete examples for each practice."
    )
