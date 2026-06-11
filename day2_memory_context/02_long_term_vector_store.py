"""
=============================================================
Day 2 – Memory & Context | Topic: Long-Term Vector Store Memory
Framework: LangChain + ChromaDB + Gemini Embeddings
=============================================================

Long-term memory persists across sessions using a vector database.
When the agent needs to recall information, it searches the store
by semantic similarity rather than exact keyword match.

Architecture
------------
  WRITE path: new memory -> embed -> store in ChromaDB
  READ path:  query -> embed -> cosine search -> top-k results

Why vector search?
------------------
  The agent asks "What do I know about deployment costs?" and gets
  back the most semantically relevant memories, even if they used
  different words when stored.

Components
----------
  GoogleGenerativeAIEmbeddings – Gemini text-embedding-004
  ChromaDB                     – Local vector store (file-backed)
  VectorStoreMemory            – Our custom memory class wrapping both
"""

import os
from datetime import datetime

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

# -- LLM + Embeddings ----------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)

embedder = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

# -- ChromaDB client (persisted to disk) ---------------------------------------
CHROMA_PATH = "./chroma_memory_db"
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)


# --- Vector Store Memory ------------------------------------------------------

class VectorStoreMemory:
    """
    Long-term memory backed by ChromaDB.

    Stores arbitrary text memories with metadata.
    Retrieves the top-k most similar memories for a given query.
    """

    def __init__(self, collection_name: str = "agent_memory", top_k: int = 3):
        self.top_k      = top_k
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"  Memory store: '{collection_name}' ({self.collection.count()} memories)")

    def remember(self, text: str, metadata: dict | None = None) -> str:
        """Store a new memory."""
        embedding = embedder.embed_query(text)
        doc_id    = f"mem_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        meta      = {"timestamp": datetime.now().isoformat(), **(metadata or {})}

        self.collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[meta],
        )
        return f"Stored memory: '{text[:60]}...'" if len(text) > 60 else f"Stored: '{text}'"

    def recall(self, query: str) -> list[dict]:
        """Retrieve top-k most relevant memories."""
        if self.collection.count() == 0:
            return []
        embedding = embedder.embed_query(query)
        results   = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(self.top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        memories = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            memories.append({
                "text":       doc,
                "metadata":   meta,
                "similarity": round(1 - dist, 3),
            })
        return memories

    def recall_as_context(self, query: str) -> str:
        """Return retrieved memories formatted as context string."""
        memories = self.recall(query)
        if not memories:
            return "No relevant memories found."
        lines = [f"[Similarity: {m['similarity']}] {m['text']}" for m in memories]
        return "Relevant memories:\n" + "\n".join(lines)

    def forget_all(self):
        """Clear all memories (useful for testing)."""
        chroma_client.delete_collection(self.collection.name)
        self.collection = chroma_client.get_or_create_collection(self.collection.name)


# --- Agent with Long-Term Memory ----------------------------------------------

class MemoryAgent:
    """An agent that stores and retrieves memories from ChromaDB."""

    def __init__(self):
        self.memory  = VectorStoreMemory(collection_name="demo_agent_memory")
        self.history = []

    def learn(self, fact: str):
        """Explicitly store a fact in long-term memory."""
        result = self.memory.remember(fact, metadata={"type": "explicit_fact"})
        print(f"  [note] {result}")

    def chat(self, user_input: str) -> str:
        """Answer using relevant memories as context."""
        # -- Retrieve relevant memories ---------------------------------
        context = self.memory.recall_as_context(user_input)
        print(f"  [search] Retrieved context:\n    {context[:300]}")

        # -- Automatically store this exchange --------------------------
        self.memory.remember(
            f"User asked: {user_input}",
            metadata={"type": "conversation"},
        )

        # -- LLM call with memory context ------------------------------
        messages = [
            SystemMessage(content=(
                "You are an assistant with long-term memory. "
                "Use the provided memory context to give personalised, accurate answers.\n\n"
                + context
            )),
            HumanMessage(content=user_input),
        ]
        response = llm.invoke(messages)

        # Store the response too
        self.memory.remember(
            f"I answered: {response.content[:200]}",
            metadata={"type": "conversation"},
        )

        return response.content


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 2 – Long-Term Vector Store Memory Demo")
    print("="*64)

    agent = MemoryAgent()

    print("\n[Phase 1: Teaching the agent facts]")
    facts = [
        "The user's name is Priya and she works at Hexaware Technologies.",
        "Priya is learning about LangGraph and multi-agent systems.",
        "Priya prefers Python over JavaScript for backend work.",
        "The team uses Google Cloud Platform for all infrastructure.",
        "The project deadline is end of Q2 2025.",
    ]
    for fact in facts:
        agent.learn(fact)

    print("\n[Phase 2: Querying with memory]")
    queries = [
        "What do you know about me?",
        "What technology stack should I use for this project?",
        "When is the project due?",
    ]
    for q in queries:
        print(f"\n> {q}")
        answer = agent.chat(q)
        print(f"  {answer[:300]}")

    print(f"\n  Total memories stored: {agent.memory.collection.count()}")


if __name__ == "__main__":
    run_demo()
