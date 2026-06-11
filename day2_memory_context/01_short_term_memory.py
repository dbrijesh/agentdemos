"""
=============================================================
Day 2 – Memory & Context | Topic: Short-Term Memory
Framework: LangChain + Gemini 2.0 Flash
=============================================================

Short-term memory = the agent's "working memory" for the current session.

Implementations shown
----------------------
  1. Raw list buffer       – simplest; grows unbounded
  2. Sliding window buffer – keeps last N messages; drops oldest
  3. Token-aware buffer    – trims when approaching context limit
  4. Summarising buffer    – compresses old context into a summary

All use LangChain's ChatMessageHistory as the underlying store.
"""

import os
from collections import deque

import tiktoken
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
)

SYSTEM = "You are a helpful assistant with memory of this conversation."


# --- Token counting helper ----------------------------------------------------

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Approximate token count using tiktoken (close enough for Gemini)."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def messages_token_count(messages: list) -> int:
    return sum(count_tokens(m.content) for m in messages)


# --- 1. Raw buffer (unbounded) ------------------------------------------------

class RawBufferMemory:
    """Simplest memory: keep every message. Will hit context limit eventually."""

    def __init__(self):
        self.history: list = [SystemMessage(content=SYSTEM)]

    def chat(self, user_input: str) -> str:
        self.history.append(HumanMessage(content=user_input))
        response = llm.invoke(self.history)
        self.history.append(AIMessage(content=response.content))
        return response.content

    def show_history(self):
        for m in self.history:
            role = type(m).__name__.replace("Message", "")
            print(f"  [{role}] {m.content[:100]}")


# --- 2. Sliding window buffer -------------------------------------------------

class SlidingWindowMemory:
    """Keep the last `window` human+AI message pairs."""

    def __init__(self, window: int = 5):
        self.window  = window
        self.system  = SystemMessage(content=SYSTEM)
        self.pairs: deque = deque(maxlen=window)  # each item = (HumanMsg, AIMsg)

    def _build_messages(self) -> list:
        msgs = [self.system]
        for human, ai in self.pairs:
            msgs.extend([human, ai])
        return msgs

    def chat(self, user_input: str) -> str:
        messages = self._build_messages() + [HumanMessage(content=user_input)]
        response = llm.invoke(messages)
        self.pairs.append((HumanMessage(content=user_input),
                           AIMessage(content=response.content)))
        return response.content

    def show_history(self):
        print(f"  Window: {len(self.pairs)}/{self.window} pairs")
        for h, a in self.pairs:
            print(f"  [Human] {h.content[:80]}")
            print(f"  [AI]    {a.content[:80]}")


# --- 3. Token-aware buffer ----------------------------------------------------

class TokenAwareMemory:
    """Drop oldest messages when approaching the token budget."""

    def __init__(self, max_tokens: int = 2000):
        self.max_tokens = max_tokens
        self.system     = SystemMessage(content=SYSTEM)
        self.history: list = []

    def _trim(self):
        while self.history and messages_token_count(self.history) > self.max_tokens:
            self.history.pop(0)   # drop oldest message
            if self.history and isinstance(self.history[0], AIMessage):
                self.history.pop(0)  # keep human/AI pairs intact

    def chat(self, user_input: str) -> str:
        self.history.append(HumanMessage(content=user_input))
        messages  = [self.system] + self.history
        response  = llm.invoke(messages)
        self.history.append(AIMessage(content=response.content))
        self._trim()
        return response.content

    def show_history(self):
        tokens = messages_token_count(self.history)
        print(f"  Tokens in buffer: {tokens}/{self.max_tokens}")


# --- 4. Summarising buffer ----------------------------------------------------

class SummarizingMemory:
    """
    When history exceeds the threshold, compress the oldest half into
    a running summary.  Preserves semantic content while freeing tokens.
    """

    def __init__(self, summarize_after: int = 6):
        self.summarize_after = summarize_after
        self.summary: str    = ""
        self.recent: list    = []

    def _maybe_summarize(self):
        if len(self.recent) < self.summarize_after:
            return
        old_msgs  = self.recent[:self.summarize_after // 2]
        old_text  = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
            for m in old_msgs
        )
        summary_prompt = (
            f"Summarise this conversation excerpt in 2-3 sentences:\n\n{old_text}"
        )
        new_summary   = llm.invoke(summary_prompt).content
        self.summary  = (self.summary + "\n" + new_summary).strip()
        self.recent   = self.recent[self.summarize_after // 2:]

    def _build_messages(self) -> list:
        system_content = SYSTEM
        if self.summary:
            system_content += f"\n\nConversation summary so far:\n{self.summary}"
        return [SystemMessage(content=system_content)] + self.recent

    def chat(self, user_input: str) -> str:
        self.recent.append(HumanMessage(content=user_input))
        response = llm.invoke(self._build_messages())
        self.recent.append(AIMessage(content=response.content))
        self._maybe_summarize()
        return response.content

    def show_history(self):
        print(f"  Summary: {self.summary[:150] if self.summary else 'None yet'}")
        print(f"  Recent messages: {len(self.recent)}")


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 2 – Short-Term Memory Demo")
    print("="*64)

    conversation = [
        "My name is Alex and I'm learning about AI agents.",
        "What is the ReAct pattern?",
        "How does it compare to Plan-and-Execute?",
        "Can you remind me what my name is?",   # tests memory retention
        "What were the two patterns we discussed?",
    ]

    print("\n-- Sliding Window Memory (window=3 pairs) --")
    mem = SlidingWindowMemory(window=3)
    for msg in conversation:
        print(f"\n> {msg}")
        resp = mem.chat(msg)
        print(f"  {resp[:200]}")
    mem.show_history()

    print("\n\n-- Summarising Memory --")
    mem2 = SummarizingMemory(summarize_after=4)
    for msg in conversation:
        print(f"\n> {msg}")
        resp = mem2.chat(msg)
        print(f"  {resp[:200]}")
    mem2.show_history()


if __name__ == "__main__":
    run_demo()
