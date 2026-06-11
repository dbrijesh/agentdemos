"""
=============================================================
Day 1 – Agent Architecture | Pattern: Reflexion
Framework: OpenAI SDK  (Gemini 2.0 Flash via OpenAI-compat API)
=============================================================

Reflexion: Language Agents with Verbal Reinforcement Learning
Paper: Shinn et al., 2023  https://arxiv.org/abs/2303.11366

Core Idea
---------
  Instead of asking the LLM to get it right in one shot, we run a
  self-improvement loop: generate -> critique -> revise -> critique -> …

  This mimics how humans improve writing through drafts and feedback.

Loop
----
  User Query
      |
      v
  [Generator]  -> Draft_0
      |
  +-- [Critic]  -> Critique_0  ("What's wrong? Score 0-10")
  |       |
  |   score ≥ threshold? --- YES ---> FINAL ANSWER
  |       | NO
  |       v
  |   [Revisor]  -> Draft_1
  |       |
  +-------+  (repeat up to max_rounds)

Three LLM roles
---------------
  Generator – Writes the initial draft
  Critic    – Evaluates quality and identifies gaps (returns JSON score + feedback)
  Revisor   – Incorporates critique to produce an improved draft

Tools: search_web can be used inside Generator/Revisor for grounding.
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from tools import OPENAI_TOOLS, TOOL_MAP

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = "gemini-2.5-flash"

QUALITY_THRESHOLD = 8   # score out of 10; stop when reached
MAX_ROUNDS        = 4   # maximum critique-revise cycles


# --- Generator ----------------------------------------------------------------

def generate(query: str) -> str:
    """Produce an initial draft, using tools if needed."""
    messages = [
        {"role": "system", "content": "You are a thorough writer. Research if needed, then write a complete, accurate response."},
        {"role": "user",   "content": query},
    ]
    for _ in range(4):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages,
            tools=OPENAI_TOOLS, tool_choice="auto",
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or "(empty)"
        messages.append(msg)
        for tc in msg.tool_calls:
            obs = TOOL_MAP[tc.function.name](**json.loads(tc.function.arguments))
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(obs)})
    return "(generator hit limit)"


# --- Critic -------------------------------------------------------------------

def critique(query: str, draft: str) -> dict:
    """
    Evaluate a draft.  Returns {"score": int, "feedback": str}.
    Score: 0 = terrible, 10 = perfect.
    """
    prompt = (
        f"You are a strict quality critic. Evaluate this response to the query below.\n\n"
        f"Query: {query}\n\n"
        f"Draft:\n{draft}\n\n"
        "Return ONLY valid JSON with two keys:\n"
        '  "score"    : integer 0-10 (10 = perfect)\n'
        '  "feedback" : string listing specific improvements needed (empty string if score==10)'
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"score": 5, "feedback": raw}


# --- Revisor ------------------------------------------------------------------

def revise(query: str, draft: str, feedback: str) -> str:
    """Rewrite the draft incorporating the critic's feedback."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a skilled editor. Rewrite the draft to address all feedback. "
                "Use tools if you need to fill in missing information."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Query: {query}\n\nCurrent draft:\n{draft}\n\n"
                f"Critic feedback:\n{feedback}\n\n"
                "Write an improved version that addresses all issues."
            ),
        },
    ]
    for _ in range(4):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages,
            tools=OPENAI_TOOLS, tool_choice="auto",
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or draft
        messages.append(msg)
        for tc in msg.tool_calls:
            obs = TOOL_MAP[tc.function.name](**json.loads(tc.function.arguments))
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(obs)})
    return draft


# --- Reflexion Agent ----------------------------------------------------------

def reflexion_agent(query: str) -> str:
    print(f"\n{'='*64}")
    print(f"  Reflexion Agent  |  OpenAI SDK + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    # -- Initial draft --------------------------------------------------
    print("\n[Round 0] GENERATING initial draft...")
    draft = generate(query)
    print(f"  Draft (excerpt): {draft[:300]}")

    for rnd in range(1, MAX_ROUNDS + 1):
        # -- Critique ----------------------------------------------------
        print(f"\n[Round {rnd}] CRITIQUING draft...")
        evaluation = critique(query, draft)
        score    = evaluation.get("score", 5)
        feedback = evaluation.get("feedback", "")
        print(f"  Score: {score}/10")
        print(f"  Feedback: {feedback[:300]}")

        if score >= QUALITY_THRESHOLD:
            print(f"\n  [OK] Quality threshold ({QUALITY_THRESHOLD}) reached. Accepting.")
            break

        # -- Revise ------------------------------------------------------
        print(f"\n[Round {rnd}] REVISING based on feedback...")
        draft = revise(query, draft, feedback)
        print(f"  Revised (excerpt): {draft[:300]}")

    print(f"\n[OK] FINAL ANSWER (score {score}/10):\n{draft}")
    return draft


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    reflexion_agent(
        "Write a concise technical explanation (300 words) of the Reflexion agent "
        "pattern: what it is, how it works, and two real-world use cases."
    )
