"""
=============================================================
Day 1 – Agent Architecture | Pattern: Plan-and-Execute
Framework: OpenAI SDK  (Gemini 2.0 Flash via OpenAI-compat API)
=============================================================

Plan-and-Execute separates reasoning into two distinct phases:

  Phase 1 – PLAN  : A Planner LLM produces a structured list of steps.
  Phase 2 – EXECUTE : An Executor LLM runs each step, optionally using tools.
  Phase 3 – SYNTHESIZE : A final LLM call combines all step results.

Why this beats raw ReAct for structured tasks
----------------------------------------------
  • The full plan is visible upfront -> easier to debug.
  • Each step is independent -> can be parallelised or retried.
  • Fewer wasted tokens on "thinking aloud" mid-stream.

Flow
----
  User Query
      |
      v
  [Planner]  ->  ["Step 1: ...", "Step 2: ...", ..., "Step N: ..."]
                        |
              for each step:
                        v
               [Executor + Tools]  ->  step_result_i
                        |
                        v
               [Synthesizer]  ->  Final Answer

Tools
-----
  search_web        – Tavily real-time web search
  send_notification – Pushover push notification
"""

import json
import os
from datetime import date
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from tools import OPENAI_TOOLS, TOOL_MAP

load_dotenv()
CURRENT_YEAR = date.today().year

# -- Client ---------------------------------------------------------------------
client = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = "gemini-2.5-flash"


# --- Phase 1: Planner ---------------------------------------------------------

def plan(query: str) -> list[str]:
    """Ask the LLM to decompose a query into concrete, ordered steps."""
    prompt = (
        "You are a task planner. Break the following user request into a numbered list "
        "of clear, concrete steps. Return ONLY valid JSON: a list of strings.\n\n"
        f"Request: {query}"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    # Gemini may wrap the list in {"steps": [...]} or return a plain list
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return parsed
    # unwrap first list value found
    for v in parsed.values():
        if isinstance(v, list):
            return v
    return [raw]


# --- Phase 2: Executor --------------------------------------------------------

def execute_step(step: str, context: str) -> str:
    """Execute a single step, using tools if needed."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a capable executor. Carry out the given step using tools if needed. "
                "You have access to web search and push notifications.\n\n"
                f"Context from previous steps:\n{context or 'None yet.'}"
            ),
        },
        {"role": "user", "content": f"Execute this step: {step}"},
    ]

    # Simple single-turn tool loop for the step
    for _ in range(4):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=OPENAI_TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            return msg.content or "(no output)"

        messages.append(msg)
        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            observation = TOOL_MAP[fn_name](**fn_args)
            messages.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      str(observation),
            })

    return "(executor hit iteration limit)"


# --- Phase 3: Synthesizer -----------------------------------------------------

def synthesize(query: str, steps: list[str], results: list[str]) -> str:
    """Combine all step results into a final coherent answer."""
    step_log = "\n".join(
        f"Step {i+1}: {s}\nResult: {r}" for i, (s, r) in enumerate(zip(steps, results))
    )
    prompt = (
        f"Original request: {query}\n\n"
        f"Execution log:\n{step_log}\n\n"
        "Write a concise, well-structured final answer based on the above."
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


# --- Plan-and-Execute Agent ---------------------------------------------------

def plan_execute_agent(query: str) -> str:
    """Full Plan-and-Execute pipeline."""
    print(f"\n{'='*64}")
    print(f"  Plan-and-Execute  |  OpenAI SDK + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    # -- Plan ----------------------------------------------------------
    print("\n[PLANNING]")
    steps = plan(query)
    for i, s in enumerate(steps, 1):
        print(f"  {i}. {s}")

    # -- Execute --------------------------------------------------------
    results: list[str] = []
    context = ""
    for i, step in enumerate(steps, 1):
        print(f"\n[EXECUTE Step {i}/{len(steps)}] {step}")
        result = execute_step(step, context)
        results.append(result)
        context += f"\nStep {i} ({step}): {result}"
        print(f"  -> {result[:200]}")

    # -- Synthesize -----------------------------------------------------
    print("\n[SYNTHESIZING]")
    answer = synthesize(query, steps, results)
    print(f"\n[OK] FINAL ANSWER:\n{answer}")
    return answer


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    plan_execute_agent(
        f"Research the best practices for deploying AI agents in production in {CURRENT_YEAR}. "
        "Cover: observability, safety guardrails, and cost management. "
        "Send a push notification with the single most important tip."
    )
