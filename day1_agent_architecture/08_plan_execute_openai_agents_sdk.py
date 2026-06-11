"""
=============================================================
Day 1 – Agent Architecture | Pattern: Plan-and-Execute
Framework: OpenAI Agents SDK  (Gemini 2.5 Flash)
=============================================================

The OpenAI Agents SDK shines for multi-agent orchestration.
This file shows the Plan-and-Execute pattern using three
specialised agents that hand off work to each other:

  User Query
      |
      v
  [PlannerAgent]   – no tools; decomposes the query into N steps
      |                returns structured JSON: {"steps": ["...", ...]}
      v
  [ExecutorAgent]  – has search_web; runs each step independently
      | (loop)        returns a plain-text result per step
      v
  [SynthesizerAgent] – no tools; combines all step results into a
                       single polished final answer

Why split into three agents?
-----------------------------
  • Separation of concerns: planning LLM ≠ execution LLM
  • Each agent's context stays small and focused
  • Step results can be parallelised (Runner.run_sync is sequential
    here for clarity; swap for asyncio.gather to parallelise)
  • Easy to swap in a different executor (e.g., code-runner) per step

Key SDK concepts shown
-----------------------
  output_type   – Pydantic model for structured JSON output (Planner)
  multi-agent   – orchestrating multiple Agent instances manually
  Runner.run_sync – synchronous single-agent call

Tools
-----
  search_web        – Tavily real-time web search
  send_notification – Pushover push notification (sent by Synthesizer)
"""

import json
import os
from datetime import date
from typing import Any

import requests
from dotenv import load_dotenv
from langsmith import traceable
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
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
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-PlanExecute")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

# -- Gemini client -------------------------------------------------------------
_gemini_client = AsyncOpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
set_default_openai_client(_gemini_client)
set_default_openai_api("chat_completions")
set_tracing_disabled(True)


# -- Structured output schema for Planner --------------------------------------

class ExecutionPlan(BaseModel):
    steps: list[str] = Field(description="Ordered list of 3-5 concrete research steps")
    rationale: str   = Field(description="One sentence explaining the overall strategy")


# -- Tools for Executor --------------------------------------------------------

@function_tool
def search_web(query: str, max_results: int = 4) -> str:
    """Search the web for current, real-time information using Tavily."""
    try:
        from tavily import TavilyClient
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=max_results)
        return "\n\n".join(
            f"[{i+1}] {r['title']}\n{r['content'][:500]}"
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


# -- Three specialised agents --------------------------------------------------

planner_agent = Agent(
    name="Planner",
    instructions=(
        f"Today's date is {date.today().strftime('%B %d, %Y')}. "
        "You are a planning assistant. Given a research query, decompose it into "
        "3-5 clear, concrete research steps. Each step should be independently "
        "searchable. Return ONLY valid JSON matching the schema — no extra text."
    ),
    output_type=ExecutionPlan,
    model="gemini-2.5-flash",
)

executor_agent = Agent(
    name="Executor",
    instructions=(
        f"Today's date is {date.today().strftime('%B %d, %Y')}. "
        "You are a research executor. You will be given a single research step. "
        "Use search_web to find accurate, up-to-date information for that step. "
        "Return a concise 2-4 sentence summary of what you found. "
        "Always search; never answer from memory."
    ),
    tools=[search_web],
    model="gemini-2.5-flash",
)

synthesizer_agent = Agent(
    name="Synthesizer",
    instructions=(
        "You are a synthesis assistant. You will receive the original query, "
        "the execution plan, and the results for each step. "
        "Combine them into a single, well-structured final answer. "
        "Be concise but complete. After writing the answer, call send_notification "
        "with a short summary (≤100 chars) as the message."
    ),
    tools=[send_notification],
    model="gemini-2.5-flash",
)


# -- Plan-and-Execute orchestrator ---------------------------------------------

@traceable(name="PlanExecute-OpenAIAgentsSDK")
def plan_execute_agent(query: str) -> str:
    """Orchestrate the Planner -> Executor(s) -> Synthesizer pipeline."""
    print(f"\n{'='*64}")
    print(f"  Plan-and-Execute  |  OpenAI Agents SDK + Gemini 2.5 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}\n")

    # Phase 1: Plan ---------------------------------------------------------
    print("[Phase 1: Planning]")
    plan_result = Runner.run_sync(planner_agent, query)

    # output_type=ExecutionPlan means final_output is already an ExecutionPlan
    plan: ExecutionPlan = plan_result.final_output
    print(f"  Rationale: {plan.rationale}")
    for i, step in enumerate(plan.steps, 1):
        print(f"  Step {i}: {step}")

    # Phase 2: Execute each step --------------------------------------------
    print("\n[Phase 2: Executing steps]")
    step_results: list[str] = []
    for i, step in enumerate(plan.steps, 1):
        print(f"\n  -- Step {i}/{len(plan.steps)}: {step}")
        exec_result = Runner.run_sync(executor_agent, step)
        result_text = exec_result.final_output or ""
        step_results.append(f"Step {i} ({step}):\n{result_text}")
        print(f"  Result: {result_text[:200]}")

    # Phase 3: Synthesize ---------------------------------------------------
    print("\n[Phase 3: Synthesising]")
    synthesis_input = (
        f"Original query: {query}\n\n"
        f"Plan rationale: {plan.rationale}\n\n"
        + "\n\n".join(step_results)
    )
    synth_result = Runner.run_sync(synthesizer_agent, synthesis_input)
    final_answer  = synth_result.final_output or ""

    print(f"\n{'='*64}")
    print(f"[OK] FINAL ANSWER:\n{final_answer}")
    print(f"{'='*64}")
    return final_answer


# -- Entry point ---------------------------------------------------------------

if __name__ == "__main__":
    plan_execute_agent(
        f"Research the best practices for deploying AI agents in production in {CURRENT_YEAR}. "
        "Cover: observability, safety guardrails, and cost management. "
        "Give concrete advice for each area."
    )
