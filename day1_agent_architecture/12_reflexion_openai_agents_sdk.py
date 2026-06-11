"""
=============================================================
Day 1 – Agent Architecture | Pattern: Reflexion
Framework: OpenAI Agents SDK  (Gemini 2.5 Flash)
=============================================================

Reflexion: Language Agents with Verbal Reinforcement Learning
Paper: Shinn et al., 2023  https://arxiv.org/abs/2303.11366

This file implements Reflexion using the OpenAI Agents SDK with
two specialised agents that alternate roles:

  User Query
      |
      v
  [GeneratorAgent]  – searches + writes the initial draft
      |
  +--> [CriticAgent]  – evaluates quality; returns Critique(score, feedback)
  |       |
  |   score >= 8? ----YES----> FINAL ANSWER  (send notification)
  |       | NO
  |       v
  |   GeneratorAgent (revised prompt with prior draft + critique)
  +---+  (loop up to MAX_ROUNDS)

Key SDK concepts shown
-----------------------
  output_type   – Pydantic model for structured critique output
  multi-agent   – two agents, manually orchestrated in a loop
  context passing – revised_prompt grows richer each round

Why Reflexion beats single-shot generation
-------------------------------------------
  • Critic identifies specific gaps (not just "improve it")
  • Generator sees its own previous answer alongside feedback
  • Score threshold makes the loop terminate deterministically
  • Each round can trigger new searches for missing evidence

Tools
-----
  search_web        – Tavily real-time web search (GeneratorAgent only)
  send_notification – Pushover when final answer is approved
"""

import os
from datetime import date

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
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-Reflexion")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR     = date.today().year
QUALITY_THRESHOLD = 8
MAX_ROUNDS        = 4

# -- Gemini client -------------------------------------------------------------
_gemini_client = AsyncOpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
set_default_openai_client(_gemini_client)
set_default_openai_api("chat_completions")
set_tracing_disabled(True)


# -- Structured output for Critic ----------------------------------------------

class Critique(BaseModel):
    score:       int        = Field(description="Quality score 0-10")
    strengths:   list[str]  = Field(description="What the answer does well")
    weaknesses:  list[str]  = Field(description="Specific gaps or inaccuracies")
    suggestions: list[str]  = Field(description="Concrete improvements for the next draft")


# -- Tools ---------------------------------------------------------------------

@function_tool
def search_web(query: str, max_results: int = 3) -> str:
    """Search the web for current, real-time information using Tavily."""
    try:
        from tavily import TavilyClient
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=max_results)
        return "\n\n".join(
            f"[{i+1}] {r['title']}\n{r['content'][:400]}"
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


# -- Two specialised agents ----------------------------------------------------

generator_agent = Agent(
    name="Generator",
    instructions=(
        f"Today's date is {date.today().strftime('%B %d, %Y')}. "
        "You are a research writer. Use search_web to gather up-to-date facts, "
        "then write a comprehensive, well-structured answer. "
        "If you are given a previous draft and critique, address every weakness "
        "listed and search for any missing evidence before rewriting. "
        "Never answer from memory alone — always search for current data."
    ),
    tools=[search_web],
    model="gemini-2.5-flash",
)

critic_agent = Agent(
    name="Critic",
    instructions=(
        "You are a rigorous quality evaluator. You will receive a query and a draft answer. "
        "Score it 0-10 (10 = publication-ready, covers all aspects with evidence). "
        "Be demanding: scores of 8+ require strong evidence AND complete coverage. "
        "Identify specific weaknesses and give actionable suggestions. "
        "Return structured JSON only — no extra text."
    ),
    output_type=Critique,
    model="gemini-2.5-flash",
)


# -- Reflexion loop ------------------------------------------------------------

@traceable(name="Reflexion-OpenAIAgentsSDK")
def reflexion_agent(query: str) -> str:
    """Run the Reflexion loop: generate -> critique -> revise until quality threshold."""
    print(f"\n{'='*64}")
    print(f"  Reflexion Agent  |  OpenAI Agents SDK + Gemini 2.5 Flash")
    print(f"  Query: {query}")
    print(f"  Threshold: {QUALITY_THRESHOLD}/10  |  Max rounds: {MAX_ROUNDS}")
    print(f"{'='*64}\n")

    draft    = ""
    critique = None

    for round_num in range(1, MAX_ROUNDS + 1):
        print(f"\n{'-'*50}")
        print(f"[Round {round_num}] Generating answer...")

        # Build generator prompt (richer each round)
        if round_num == 1:
            gen_prompt = query
        else:
            gen_prompt = (
                f"Original query: {query}\n\n"
                f"Your previous draft (Round {round_num - 1}):\n{draft}\n\n"
                f"Critic's feedback (score {critique.score}/10):\n"
                f"Weaknesses: {chr(10).join(f'- {w}' for w in critique.weaknesses)}\n"
                f"Suggestions: {chr(10).join(f'- {s}' for s in critique.suggestions)}\n\n"
                "Please address all weaknesses and search for the missing evidence."
            )

        gen_result = Runner.run_sync(generator_agent, gen_prompt)
        draft      = gen_result.final_output or ""
        print(f"  Draft ({len(draft)} chars): {draft[:200]}...")

        # Critique
        print(f"[Round {round_num}] Critiquing...")
        critique_prompt  = f"Query: {query}\n\nDraft answer:\n{draft}"
        critique_result  = Runner.run_sync(critic_agent, critique_prompt)
        critique: Critique = critique_result.final_output

        print(f"  Score: {critique.score}/10")
        print(f"  Strengths:  {critique.strengths}")
        print(f"  Weaknesses: {critique.weaknesses}")

        if critique.score >= QUALITY_THRESHOLD:
            print(f"\n[OK] Quality threshold reached ({critique.score}/10) — done!")
            break
        else:
            print(f"  Below threshold ({critique.score} < {QUALITY_THRESHOLD}) — revising...")

    # Notify user
    try:
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data={
                "token":   os.getenv("PUSHOVER_APP_TOKEN"),
                "user":    os.getenv("PUSHOVER_USER_KEY"),
                "title":   f"Reflexion Complete (score {critique.score}/10)",
                "message": f"Rounds: {round_num} | {draft[:80]}",
            },
            timeout=10,
        )
    except Exception:
        pass

    print(f"\n{'='*64}")
    print(f"[OK] FINAL ANSWER (round {round_num}, score {critique.score}/10):")
    print(draft)
    print(f"{'='*64}")
    return draft


# -- Entry point ---------------------------------------------------------------

if __name__ == "__main__":
    reflexion_agent(
        f"Explain why ReAct, Plan-and-Execute, and Reflexion are the three foundational "
        f"agent patterns every AI engineer should know in {CURRENT_YEAR}. "
        "Give a concrete use case for each pattern."
    )
