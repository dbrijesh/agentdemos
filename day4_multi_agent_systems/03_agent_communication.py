"""
=============================================================
Day 4 – Multi-Agent Systems | Topic: Agent Communication Protocols
Framework: LangGraph + Gemini 2.0 Flash
=============================================================

Agent communication protocols define HOW agents exchange information.
Poor communication leads to: context loss, duplicated work, conflicting outputs.

Protocols shown
---------------
  1. Shared Message Bus  – Agents post to a common message list (LangGraph default)
  2. Typed Messages      – Structured envelopes with sender/receiver/type
  3. Blackboard Pattern  – Central state that all agents read/write
  4. Direct Handoff      – Agent A passes its complete output to Agent B

Message types
-------------
  TASK        – "I need you to do X"
  RESULT      – "I completed X, here is the output"
  QUESTION    – "I need clarification on Y before proceeding"
  BROADCAST   – "All agents should know: Z"
  ESCALATION  – "I cannot handle this, routing up"
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Annotated, Any

from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day4-Communication")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)


# --- Typed message protocol ---------------------------------------------------

class MessageType(str, Enum):
    TASK       = "TASK"
    RESULT     = "RESULT"
    QUESTION   = "QUESTION"
    BROADCAST  = "BROADCAST"
    ESCALATION = "ESCALATION"


@dataclass
class AgentMessage:
    """Structured communication envelope between agents."""
    sender:      str
    receiver:    str           # agent name or "ALL" for broadcast
    msg_type:    MessageType
    content:     str
    metadata:    dict = field(default_factory=dict)
    timestamp:   str  = field(default_factory=lambda: datetime.now().isoformat())

    def __str__(self) -> str:
        return (
            f"[{self.msg_type.value}] "
            f"{self.sender} -> {self.receiver}: "
            f"{self.content[:120]}"
        )


class MessageBus:
    """In-memory message bus for agent communication."""

    def __init__(self):
        self._messages: list[AgentMessage] = []

    def publish(self, msg: AgentMessage):
        self._messages.append(msg)
        print(f"  [msg] {msg}")

    def get_for(self, agent: str) -> list[AgentMessage]:
        return [m for m in self._messages if m.receiver in (agent, "ALL")]

    def get_by_type(self, msg_type: MessageType) -> list[AgentMessage]:
        return [m for m in self._messages if m.msg_type == msg_type]

    def get_thread(self) -> list[str]:
        return [str(m) for m in self._messages]


bus = MessageBus()


# --- Blackboard state ---------------------------------------------------------

class Blackboard(TypedDict):
    """
    Shared state visible to all agents.
    Each agent reads what it needs and writes its contribution.
    """
    original_query:   str
    research_findings: str
    analysis:          str
    draft_answer:      str
    final_answer:      str
    flags:             list[str]   # broadcast signals ("NEEDS_MORE_RESEARCH", etc.)
    messages:          Annotated[list, add_messages]


# --- Agents using typed message protocol --------------------------------------

def research_agent_node(state: Blackboard) -> dict:
    """Researcher: posts findings to blackboard, broadcasts completion."""
    bus.publish(AgentMessage(
        sender="researcher", receiver="ALL",
        msg_type=MessageType.BROADCAST,
        content="Starting research phase",
    ))

    from tavily import TavilyClient
    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(state["original_query"], max_results=3)
        findings = "\n".join(
            f"• {r['title']}: {r['content'][:200]}"
            for r in results.get("results", [])
        )
    except Exception as e:
        findings = f"Search unavailable: {e}"

    bus.publish(AgentMessage(
        sender="researcher", receiver="analyst",
        msg_type=MessageType.RESULT,
        content=f"Research complete. Findings: {findings[:300]}",
    ))

    return {"research_findings": findings,
            "messages": [HumanMessage(content=f"Research: {findings[:300]}")]}


def analyst_agent_node(state: Blackboard) -> dict:
    """Analyst: reads research, writes analysis to blackboard."""
    # Check for escalation flags
    if "NEEDS_EXPERT_REVIEW" in state.get("flags", []):
        bus.publish(AgentMessage(
            sender="analyst", receiver="supervisor",
            msg_type=MessageType.ESCALATION,
            content="Expert review requested before analysis",
        ))

    response = llm.invoke([
        SystemMessage(content=(
            "You are an analyst. Synthesise the research findings into key insights."
        )),
        HumanMessage(content=(
            f"Query: {state['original_query']}\n\n"
            f"Research:\n{state['research_findings']}"
        )),
    ])

    bus.publish(AgentMessage(
        sender="analyst", receiver="writer",
        msg_type=MessageType.RESULT,
        content=f"Analysis: {response.content[:200]}",
    ))

    return {"analysis": response.content,
            "messages": [HumanMessage(content=f"Analysis: {response.content[:200]}")]}


def writer_agent_node(state: Blackboard) -> dict:
    """Writer: receives analysis, produces final answer."""
    response = llm.invoke([
        SystemMessage(content=(
            "You are a writer. Produce a clear, well-structured final answer "
            "based on the research and analysis."
        )),
        HumanMessage(content=(
            f"Query: {state['original_query']}\n\n"
            f"Research: {state['research_findings']}\n\n"
            f"Analysis: {state['analysis']}"
        )),
    ])

    bus.publish(AgentMessage(
        sender="writer", receiver="user",
        msg_type=MessageType.RESULT,
        content=f"Final answer ready: {response.content[:200]}",
    ))

    return {"final_answer": response.content,
            "messages": [HumanMessage(content=f"Final: {response.content[:200]}")]}


# -- Build pipeline graph -------------------------------------------------------

builder = StateGraph(Blackboard)
builder.add_node("research", research_agent_node)
builder.add_node("analyse",  analyst_agent_node)
builder.add_node("write",    writer_agent_node)

builder.set_entry_point("research")
builder.add_edge("research", "analyse")
builder.add_edge("analyse",  "write")
builder.add_edge("write",    END)

graph = builder.compile()


# --- Demo ---------------------------------------------------------------------

@traceable(name="AgentComm-LangGraph")
def run_demo():
    print("\n" + "="*64)
    print("  Day 4 – Agent Communication Demo")
    print("  Protocol: Typed Messages + Blackboard Pattern")
    print("="*64)

    query = f"What are the main challenges in deploying LLM agents in enterprise environments in {CURRENT_YEAR}?"

    print(f"\nQuery: {query}\n")

    state = graph.invoke({
        "original_query":    query,
        "research_findings": "",
        "analysis":          "",
        "draft_answer":      "",
        "final_answer":      "",
        "flags":             [],
        "messages":          [],
    })

    print("\n[Message Bus Thread]")
    for msg in bus.get_thread():
        print(f"  {msg}")

    print(f"\n[OK] FINAL ANSWER:\n{state['final_answer'][:500]}")

    print(f"\n[Communication Stats]")
    for mtype in MessageType:
        count = len(bus.get_by_type(mtype))
        if count:
            print(f"  {mtype.value}: {count} messages")


if __name__ == "__main__":
    run_demo()
