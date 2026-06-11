"""
=============================================================
Day 1 – Agent Architecture | Pattern: ReAct
Framework: OpenAI SDK  (Gemini 2.0 Flash via OpenAI-compat API)
=============================================================

ReAct = Reasoning + Acting
Paper: "ReAct: Synergizing Reasoning and Acting in Language Models"
       Yao et al., 2022  https://arxiv.org/abs/2210.03629

The Loop
--------
  User Query
      |
      v
  [LLM: Thought + possible tool_call]
      |
      +-- no tool_call ---> FINAL ANSWER  (done)
      |
      +-- tool_call(s)
              |
              v
          [Tool executes]  ->  Observation string
              |
              +---------------------------> [LLM: next Thought]

Gemini is accessed through Google's OpenAI-compatible endpoint so
we can use the familiar openai.OpenAI client without any extra SDK.

Tools
-----
  search_web        – Tavily real-time web search
  send_notification – Pushover push notification
"""

import json
import os
from datetime import date

from dotenv import load_dotenv
from openai import OpenAI

from tools import OPENAI_TOOLS, TOOL_MAP

load_dotenv()
CURRENT_YEAR = date.today().year

# -- Client: Gemini via OpenAI-compatible endpoint -----------------------------
client = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """\
You are a diligent research assistant that follows the ReAct pattern.

For every task, follow this exact cycle:
  THOUGHT   – Reason about what you know and what information you still need.
  ACTION    – Call a tool to gather information or take an action.
  OBSERVATION – Absorb the tool's result before thinking again.

Keep cycling until you have enough information to give a complete final answer.
When you are done, respond without calling any tools."""


# --- ReAct Agent --------------------------------------------------------------

def react_agent(query: str, max_steps: int = 8) -> str:
    """
    Run the ReAct loop.

    Each step either:
      (a) produces a final answer (no tool_calls) -> return
      (b) calls one or more tools -> append observations -> continue
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": query},
    ]

    print(f"\n{'='*64}")
    print(f"  ReAct Agent  |  OpenAI SDK + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    for step in range(1, max_steps + 1):
        # -- LLM call --------------------------------------------------
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=OPENAI_TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        # -- No tool call -> final answer --------------------------------
        if not msg.tool_calls:
            print(f"\n[Step {step}] [OK] FINAL ANSWER")
            print(f"  {msg.content}")
            return msg.content

        # -- Tool calls -------------------------------------------------
        messages.append(msg)  # assistant message (may include thought in .content)

        if msg.content:
            print(f"\n[Step {step}] THOUGHT: {msg.content.strip()}")

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)

            print(f"\n  -> ACTION: {fn_name}({fn_args})")
            observation = TOOL_MAP[fn_name](**fn_args)
            print(f"  <- OBSERVE: {str(observation)[:300]}")

            messages.append({
                "role":         "tool",
                "tool_call_id": tc.id,
                "content":      str(observation),
            })

    return "[!] Reached maximum steps without a final answer."


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    react_agent(
        f"Find the top 3 AI agent frameworks gaining traction in {CURRENT_YEAR}. "
        "For each, give one sentence on why it stands out. "
        "Then send me a push notification summarising the winner."
    )
