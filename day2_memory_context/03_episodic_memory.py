"""
=============================================================
Day 2 – Memory & Context | Topic: Episodic Memory
Framework: LangChain + ChromaDB + Gemini 2.0 Flash
=============================================================

Episodic memory stores specific events with timestamps, allowing
agents to recall "what happened when" — just like human episodic memory.

Use cases
---------
  • Audit trails: "What did the agent do at 2pm?"
  • Debugging:    Replay agent decisions chronologically
  • Continuity:   "Last time we talked you mentioned X"
  • Learning:     Identify recurring patterns across sessions

Structure of an episode
-----------------------
  {
    "event_type": "tool_call" | "user_message" | "agent_response" | "observation",
    "content":    "...",
    "timestamp":  "2025-06-10T14:30:00",
    "session_id": "session_abc123",
    "metadata":   { ... }
  }

Retrieval modes
---------------
  by_time_range  – get all events in a time window
  by_similarity  – get semantically similar events
  by_session     – replay a full session
  by_event_type  – filter to a specific event category
"""

import os
import uuid
from datetime import datetime, timedelta

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)
embedder = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

chroma_client = chromadb.PersistentClient(path="./chroma_episodic_db")


# --- Episodic Memory Store ----------------------------------------------------

class EpisodicMemory:
    """
    Timestamped event store with both time-range and semantic retrieval.
    Each episode is stored with its embedding for similarity search.
    """

    def __init__(self, collection_name: str = "episodic_memory"):
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def record(
        self,
        content: str,
        event_type: str = "event",
        session_id: str | None = None,
        extra_metadata: dict | None = None,
    ) -> str:
        """Record a new episode."""
        ep_id   = str(uuid.uuid4())
        now     = datetime.now()
        meta    = {
            "event_type": event_type,
            "session_id": session_id or "default",
            "timestamp":  now.isoformat(),
            "unix_time":  now.timestamp(),
            **(extra_metadata or {}),
        }
        embedding = embedder.embed_query(content)
        self.collection.add(
            ids=[ep_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[meta],
        )
        return ep_id

    def recall_by_time_range(
        self,
        start: datetime,
        end: datetime,
        limit: int = 20,
    ) -> list[dict]:
        """Retrieve all events within a time window."""
        if self.collection.count() == 0:
            return []
        all_items = self.collection.get(include=["documents", "metadatas"])
        results   = []
        for doc, meta in zip(all_items["documents"], all_items["metadatas"]):
            ts = datetime.fromisoformat(meta["timestamp"])
            if start <= ts <= end:
                results.append({"content": doc, "metadata": meta})
        # Sort chronologically
        results.sort(key=lambda x: x["metadata"]["timestamp"])
        return results[:limit]

    def recall_by_similarity(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve semantically similar episodes."""
        if self.collection.count() == 0:
            return []
        embedding = embedder.embed_query(query)
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"content": d, "metadata": m, "similarity": round(1 - dist, 3)}
            for d, m, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    def recall_by_session(self, session_id: str) -> list[dict]:
        """Replay all events from a specific session in order."""
        if self.collection.count() == 0:
            return []
        all_items = self.collection.get(include=["documents", "metadatas"])
        results   = [
            {"content": d, "metadata": m}
            for d, m in zip(all_items["documents"], all_items["metadatas"])
            if m.get("session_id") == session_id
        ]
        results.sort(key=lambda x: x["metadata"]["timestamp"])
        return results

    def count(self) -> int:
        return self.collection.count()


# --- Agent with Episodic Memory -----------------------------------------------

class EpisodicAgent:
    def __init__(self):
        self.memory     = EpisodicMemory()
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"  Session ID: {self.session_id}")

    def chat(self, user_input: str) -> str:
        # Record the user's message as an episode
        self.memory.record(
            content=f"User said: {user_input}",
            event_type="user_message",
            session_id=self.session_id,
        )

        # Recall similar past episodes for context
        similar = self.memory.recall_by_similarity(user_input, top_k=3)
        past_context = "\n".join(
            f"- [{e['metadata']['timestamp'][:16]}] {e['content']}"
            for e in similar
            if e["metadata"]["event_type"] != "user_message"
              or e["metadata"]["session_id"] != self.session_id
        )

        messages = [
            SystemMessage(content=(
                "You are an assistant with episodic memory.\n\n"
                + (f"Relevant past episodes:\n{past_context}\n\n" if past_context else "")
                + "Use this history to give contextually aware responses."
            )),
            HumanMessage(content=user_input),
        ]
        response = llm.invoke(messages)

        # Record the response
        self.memory.record(
            content=f"Agent responded: {response.content[:300]}",
            event_type="agent_response",
            session_id=self.session_id,
        )

        return response.content


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 2 – Episodic Memory Demo")
    print("="*64)

    agent = EpisodicAgent()

    # Simulate a conversation
    exchanges = [
        "I just started working on an AI agent project using LangGraph.",
        "I ran into an error with the tool node not receiving messages.",
        "I fixed it by using ToolMessage with the correct tool_call_id.",
        "Now the ReAct loop works but it loops too many times.",
    ]

    print("\n[Recording episodic events]")
    for msg in exchanges:
        print(f"\n> {msg}")
        resp = agent.chat(msg)
        print(f"  {resp[:200]}")

    print("\n\n[Retrieving episodes from last hour]")
    now   = datetime.now()
    start = now - timedelta(hours=1)
    events = agent.memory.recall_by_time_range(start, now)
    for ev in events:
        ts = ev["metadata"]["timestamp"][:16]
        print(f"  [{ts}] [{ev['metadata']['event_type']}] {ev['content'][:100]}")

    print(f"\n[Replaying session: {agent.session_id}]")
    session_events = agent.memory.recall_by_session(agent.session_id)
    print(f"  {len(session_events)} events in this session")

    print(f"\n  Total episodic memories: {agent.memory.count()}")


if __name__ == "__main__":
    run_demo()
