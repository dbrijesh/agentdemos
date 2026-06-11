"""
=============================================================
Day 2 – Memory & Context | Topic: LangGraph Memory Persistence
Framework: LangGraph  (Gemini 2.0 Flash via langchain-google-genai)
=============================================================

LangGraph solves the "stateless graph" problem with Checkpointers.
Every node execution is saved to a store — enabling:

  1. Session continuity   – Resume a conversation after restart
  2. Multi-user isolation – Separate state per thread_id
  3. Time travel          – Roll back to any past state
  4. State inspection     – Read current or historical state at any point

Two checkpointer backends
--------------------------
  MemorySaver  – RAM (fast, lost on restart, great for testing)
  SqliteSaver  – SQLite file (persistent, survives restart, production-ready)

Both implement the same interface — swap them without changing agent code.

Key concept: thread_id
-----------------------
  Every `graph.invoke(state, config)` call includes a config:
    config = {"configurable": {"thread_id": "alice_session_1"}}

  Same thread_id = same conversation (state accumulates).
  Different thread_id = completely isolated state.
  This is how you run hundreds of users against the same graph.
"""

import os
import sqlite3

from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing import Annotated
from typing_extensions import TypedDict

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day2-Persistence")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
)

SYSTEM = "You are a helpful assistant with perfect memory of this conversation."
DB_PATH = "./langgraph_checkpoints.db"


# --- State --------------------------------------------------------------------

class ChatState(TypedDict):
    messages: Annotated[list, add_messages]


# --- Node ---------------------------------------------------------------------

def chat_node(state: ChatState) -> dict:
    """Single chat node: prepend system message, call LLM, return response."""
    messages = [SystemMessage(content=SYSTEM)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# --- Graph factory ------------------------------------------------------------

def make_graph(checkpointer):
    """
    Build and compile the chat graph with a given checkpointer.
    Swapping MemorySaver ↔ SqliteSaver requires no other code changes.
    """
    builder = StateGraph(ChatState)
    builder.add_node("chat", chat_node)
    builder.set_entry_point("chat")
    builder.add_edge("chat", END)
    return builder.compile(checkpointer=checkpointer)


# --- Helper -------------------------------------------------------------------

def send(graph, thread_id: str, user_message: str) -> str:
    """Send one message to the graph on the given thread, return AI response."""
    config = {"configurable": {"thread_id": thread_id}}
    state  = graph.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config,
    )
    return state["messages"][-1].content


# ===============================================================================
# Demo 1: MemorySaver — in-process, no disk I/O
# ===============================================================================

def demo_memory_saver():
    """
    MemorySaver keeps state in RAM.
    Show: memory within a session and isolation between thread_ids.
    """
    print("\n" + "="*60)
    print("  Demo 1: MemorySaver (in-memory checkpointer)")
    print("="*60)

    graph = make_graph(MemorySaver())

    # -- Thread A -------------------------------------------------------
    print("\n[Thread: alice]")
    r = send(graph, "alice", "Hi, my name is Alice and I work at Hexaware.")
    print(f"  > {r[:120]}")

    r = send(graph, "alice", "What company do I work at?")
    print(f"  > {r[:120]}")
    # Alice's thread: should remember "Hexaware"

    # -- Thread B -------------------------------------------------------
    print("\n[Thread: bob]")
    r = send(graph, "bob", "I'm Bob, a freelance consultant.")
    print(f"  > {r[:120]}")

    r = send(graph, "bob", "What do I do for work?")
    print(f"  > {r[:120]}")
    # Bob's thread: should remember "freelance consultant", NOT Alice's info

    # -- Verify isolation -----------------------------------------------
    print("\n[Isolation check: asking alice's graph about Bob]")
    r = send(graph, "alice", "Do you know anyone named Bob?")
    print(f"  > {r[:120]}")
    # Alice's graph should not know Bob's information


# ===============================================================================
# Demo 2: SqliteSaver — persists to disk, survives restarts
# ===============================================================================

def demo_sqlite_saver():
    """
    SqliteSaver writes checkpoints to a SQLite database.
    State persists across Python process restarts.
    """
    print("\n" + "="*60)
    print("  Demo 2: SqliteSaver (persistent checkpointer)")
    print("="*60)

    THREAD = "persistent_user_001"

    # -- Simulated Session 1 --------------------------------------------
    print("\n[Session 1: initial conversation]")
    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = make_graph(checkpointer)

        r = send(graph, THREAD, "I'm studying LangGraph for my AI training program.")
        print(f"  > {r[:150]}")

        r = send(graph, THREAD, "I find the concept of checkpointers very interesting.")
        print(f"  > {r[:150]}")

        # Inspect the current state
        config       = {"configurable": {"thread_id": THREAD}}
        current_state = graph.get_state(config)
        msg_count    = len(current_state.values.get("messages", []))
        print(f"\n  Messages in state: {msg_count}")
        print(f"  Checkpoint ID: {current_state.config['configurable'].get('checkpoint_id', 'N/A')}")

    # -- Simulated Session 2 (new graph instance, same DB) --------------
    print("\n[Session 2: new process, same database — testing persistence]")
    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph2 = make_graph(checkpointer)   # fresh graph object

        # The graph has "never seen" this thread, but the checkpointer restores state
        r = send(graph2, THREAD, "What was I studying? (Test memory persistence)")
        print(f"  > {r[:200]}")
        # Should reference LangGraph and the AI training program


# ===============================================================================
# Demo 3: State inspection and history
# ===============================================================================

def demo_state_inspection():
    """
    Show how to read current state, list history, and inspect checkpoints.
    """
    print("\n" + "="*60)
    print("  Demo 3: State Inspection & History")
    print("="*60)

    THREAD = "inspect_thread"

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph  = make_graph(checkpointer)
        config = {"configurable": {"thread_id": THREAD}}

        # Build up some history
        messages_sent = [
            "What is the ReAct agent pattern?",
            "How does it compare to Plan-and-Execute?",
            "Which is better for complex multi-step tasks?",
        ]
        for msg in messages_sent:
            send(graph, THREAD, msg)

        # -- Current state ----------------------------------------------
        print("\n[Current state]")
        state = graph.get_state(config)
        msgs  = state.values.get("messages", [])
        print(f"  Total messages: {len(msgs)}")
        print(f"  Last message: {msgs[-1].content[:150]}")

        # -- State history (all checkpoints) ---------------------------
        print("\n[Checkpoint history]")
        history = list(graph.get_state_history(config))
        print(f"  Total checkpoints: {len(history)}")
        for i, h in enumerate(history[:4]):   # show first 4
            cp_id  = h.config["configurable"].get("checkpoint_id", "N/A")
            n_msgs = len(h.values.get("messages", []))
            print(f"  [{i}] checkpoint_id={cp_id[:20]}...  messages={n_msgs}")


# ===============================================================================
# Demo 4: Time travel — resume from a past checkpoint
# ===============================================================================

def demo_time_travel():
    """
    LangGraph lets you fork the conversation from any past checkpoint.
    Useful for: A/B testing responses, debugging, replaying from known states.
    """
    print("\n" + "="*60)
    print("  Demo 4: Time Travel")
    print("="*60)

    THREAD = "time_travel_thread"

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph  = make_graph(checkpointer)
        config = {"configurable": {"thread_id": THREAD}}

        # Build a short conversation
        send(graph, THREAD, "I want to learn about vector databases.")
        send(graph, THREAD, "Tell me about ChromaDB specifically.")
        send(graph, THREAD, "What are its limitations?")

        # Get history and find checkpoint after the first message
        history = list(graph.get_state_history(config))
        print(f"\n  Full history: {len(history)} checkpoints")

        if len(history) >= 3:
            # Pick the checkpoint after the very first exchange
            early_checkpoint = history[-2]   # second-to-last = after 1st message
            cp_id = early_checkpoint.config["configurable"]["checkpoint_id"]
            msg_count = len(early_checkpoint.values.get("messages", []))
            print(f"\n  Time-travelling to checkpoint with {msg_count} messages")

            # Fork: resume from that early checkpoint with a different question
            fork_config = {
                "configurable": {
                    "thread_id":     THREAD + "_fork",   # new thread to avoid collision
                    "checkpoint_id": cp_id,
                }
            }
            # From the same starting point, take a different path
            forked_graph = make_graph(checkpointer)
            result = forked_graph.invoke(
                {"messages": [HumanMessage(content="Actually, tell me about Pinecone instead.")]},
                fork_config,
            )
            print(f"\n  Forked response: {result['messages'][-1].content[:200]}")
        else:
            print("  (Not enough history for time travel demo)")


# ===============================================================================
# Demo 5: Multi-user concurrent sessions
# ===============================================================================

def demo_multi_user():
    """
    Multiple users, each with completely isolated state, on the same graph.
    This is the production pattern: one graph definition, many thread_ids.
    """
    print("\n" + "="*60)
    print("  Demo 5: Multi-User Concurrent Sessions")
    print("="*60)

    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        graph = make_graph(checkpointer)

        # Three users interleave their conversations
        users = [
            ("user_priya",   "My name is Priya and I specialise in NLP."),
            ("user_rahul",   "My name is Rahul and I build data pipelines."),
            ("user_ananya",  "My name is Ananya and I work on computer vision."),
        ]

        print("\n[Round 1: Introductions]")
        for uid, intro in users:
            r = send(graph, uid, intro)
            print(f"  [{uid}]: {r[:100]}")

        print("\n[Round 2: Each asks about their own background]")
        for uid, _ in users:
            r = send(graph, uid, "What is my specialisation?")
            print(f"  [{uid}]: {r[:100]}")
            # Each should recall their own specialisation, not others'

        print("\n[Per-user message counts]")
        for uid, _ in users:
            cfg   = {"configurable": {"thread_id": uid}}
            state = graph.get_state(cfg)
            count = len(state.values.get("messages", []))
            print(f"  {uid}: {count} messages")


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "#"*60)
    print("  Day 2 – LangGraph Memory Persistence")
    print("  Checkpointers: MemorySaver + SqliteSaver")
    print("#"*60)

    demo_memory_saver()
    demo_sqlite_saver()
    demo_state_inspection()
    demo_time_travel()
    demo_multi_user()

    print("\n\n[OK] All demos complete.")
    print(f"  SQLite checkpoint DB: {DB_PATH}")
    print("  Inspect with: sqlite3 langgraph_checkpoints.db '.tables'")
