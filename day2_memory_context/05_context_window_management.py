"""
=============================================================
Day 2 – Memory & Context | Topic: Context Window Management
Framework: LangChain + Gemini 2.0 Flash
=============================================================

Context window management is critical in production agents.
Gemini 2.0 Flash has a 1M token context — but staying well under
it keeps latency low and cost predictable.

Strategies demonstrated
-----------------------
  1. Token counting    – Measure before sending
  2. Hard truncation   – Drop oldest messages when over budget
  3. Progressive summarisation – Compress old context into a summary
  4. Retrieval-augmented – Replace old messages with relevant excerpts
  5. Sliding window    – Keep last N turns only

Cost comparison (Gemini 2.0 Flash pricing ~2025)
  Input:  $0.075 / 1M tokens
  Output: $0.30  / 1M tokens

  10 messages × 500 tokens = 5k tokens ≈ $0.0004 / call  [OK]
  100 messages × 500 tokens = 50k tokens ≈ $0.004 / call  [OK]
  1000 messages × 500 tokens = 500k tokens ≈ $0.038 / call -> TRIM
"""

import os
from dataclasses import dataclass, field
from typing import Literal

import tiktoken
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)

enc = tiktoken.get_encoding("cl100k_base")


# --- Token utilities ----------------------------------------------------------

def count_tokens(text: str) -> int:
    return len(enc.encode(text))

def messages_tokens(messages: list) -> int:
    return sum(count_tokens(m.content) for m in messages)

def format_token_report(messages: list, budget: int) -> str:
    used = messages_tokens(messages)
    pct  = used / budget * 100
    bar  = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
    return f"  Tokens: {used:,}/{budget:,} [{bar}] {pct:.1f}%"


# --- Strategy 1: Hard truncation ---------------------------------------------

@dataclass
class TruncatingBuffer:
    """Drop oldest message pairs when over budget."""
    budget: int = 4000
    system_msg: str = "You are a helpful assistant."
    history: list = field(default_factory=list)

    def _trim(self):
        while self.history and messages_tokens(self.history) > self.budget:
            if len(self.history) >= 2:
                self.history = self.history[2:]  # drop oldest pair
            else:
                self.history.clear()

    def chat(self, user_input: str) -> str:
        self.history.append(HumanMessage(content=user_input))
        self._trim()
        msgs = [SystemMessage(content=self.system_msg)] + self.history
        response = llm.invoke(msgs)
        self.history.append(AIMessage(content=response.content))
        self._trim()
        print(format_token_report(self.history, self.budget))
        return response.content


# --- Strategy 2: Progressive summarisation ------------------------------------

@dataclass
class SummarisationBuffer:
    """
    When history exceeds threshold, summarise the oldest portion.
    Keeps a running summary + recent messages.
    """
    budget: int        = 3000
    threshold: int     = 2000   # trigger summarisation
    summary: str       = ""
    recent: list       = field(default_factory=list)

    def _maybe_summarise(self):
        if messages_tokens(self.recent) < self.threshold:
            return
        # Summarise the first half of recent messages
        half     = len(self.recent) // 2
        to_sum   = self.recent[:half]
        self.recent = self.recent[half:]

        convo_text = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
            for m in to_sum
        )
        new_summary = llm.invoke(
            f"Summarise this conversation concisely in 3-4 sentences:\n\n{convo_text}"
        ).content

        self.summary = (f"{self.summary}\n{new_summary}").strip()
        print(f"  [note] Summarised {half} messages -> summary updated")

    def _build_system(self) -> str:
        base = "You are a helpful assistant."
        if self.summary:
            return f"{base}\n\nConversation summary:\n{self.summary}"
        return base

    def chat(self, user_input: str) -> str:
        self.recent.append(HumanMessage(content=user_input))
        self._maybe_summarise()
        msgs     = [SystemMessage(content=self._build_system())] + self.recent
        response = llm.invoke(msgs)
        self.recent.append(AIMessage(content=response.content))
        self._maybe_summarise()
        print(format_token_report(self.recent, self.budget))
        return response.content


# --- Strategy 3: Context budget advisor ---------------------------------------

StrategyType = Literal["truncate", "summarise", "sliding_window"]

def recommend_strategy(
    message_count: int,
    avg_tokens_per_msg: int,
    context_limit: int = 1_000_000,
) -> dict:
    """
    Given conversation stats, recommend the best context strategy.
    Returns a dict with recommendation and reasoning.
    """
    total = message_count * avg_tokens_per_msg

    if total < context_limit * 0.2:
        return {
            "strategy": "raw_buffer",
            "reason":   f"Only {total:,} tokens — well within context limit",
            "action":   "No management needed",
        }
    elif total < context_limit * 0.6:
        return {
            "strategy": "sliding_window",
            "reason":   f"{total:,} tokens — moderate; keep last 20 turns",
            "action":   "Apply sliding_window(window=20)",
        }
    elif total < context_limit * 0.9:
        return {
            "strategy": "summarise",
            "reason":   f"{total:,} tokens — high; compress old context",
            "action":   "Apply summarisation every 30 messages",
        }
    else:
        return {
            "strategy": "retrieval_augmented",
            "reason":   f"{total:,} tokens — near limit; use semantic retrieval",
            "action":   "Store in vector DB; retrieve top-5 per query",
        }


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 2 – Context Window Management Demo")
    print("="*64)

    conversation = [
        "What is the ReAct pattern in AI agents?",
        "How does it differ from Plan-and-Execute?",
        "Give me a simple Python example of a ReAct loop.",
        "What tools should a ReAct agent have access to?",
        "How do I prevent infinite loops in ReAct?",
        "What is LangGraph and how does it help with agents?",
        "Can you compare LangChain agents vs raw OpenAI tool use?",
    ]

    print("\n-- Strategy 1: Truncating Buffer (budget: 2000 tokens) --")
    buf1 = TruncatingBuffer(budget=2000)
    for msg in conversation[:4]:
        print(f"\n> {msg}")
        resp = buf1.chat(msg)
        print(f"  {resp[:150]}")

    print("\n\n-- Strategy 2: Summarising Buffer --")
    buf2 = SummarisationBuffer(threshold=800)
    for msg in conversation:
        print(f"\n> {msg}")
        resp = buf2.chat(msg)
        print(f"  {resp[:150]}")

    print("\n\n-- Strategy 3: Context Advisor --")
    scenarios = [
        (10,  200, "Short conversation"),
        (100, 500, "Medium conversation"),
        (500, 600, "Long conversation"),
        (2000, 800, "Very long conversation"),
    ]
    for n_msgs, avg_toks, label in scenarios:
        rec = recommend_strategy(n_msgs, avg_toks)
        print(f"\n  {label} ({n_msgs} msgs × {avg_toks} tok/msg):")
        print(f"    Strategy: {rec['strategy']}")
        print(f"    Reason:   {rec['reason']}")
        print(f"    Action:   {rec['action']}")


if __name__ == "__main__":
    run_demo()
