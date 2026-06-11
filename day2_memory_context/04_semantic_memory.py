"""
=============================================================
Day 2 – Memory & Context | Topic: Semantic Memory
Framework: LangChain + ChromaDB + Gemini 2.0 Flash
=============================================================

Semantic memory stores timeless facts and concepts, organised by meaning.
Unlike episodic memory (tied to events), semantic memory holds general
knowledge: "Python is a programming language", "Gemini supports tool use".

Key operations
--------------
  learn(concept, description) – store a fact with optional tags
  recall(query)               – retrieve most relevant facts by similarity
  forget(concept)             – remove a specific memory
  update(concept, new_info)   – update a memory with new information
  consolidate()               – merge near-duplicate memories

The agent uses semantic memory to build up a personal knowledge base
that grows richer over time.
"""

import os
import uuid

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

chroma_client = chromadb.PersistentClient(path="./chroma_semantic_db")


# --- Semantic Memory Store ----------------------------------------------------

class SemanticMemory:
    """
    Knowledge base using embedding similarity for retrieval.

    Supports CRUD operations on facts, with optional category tags.
    """

    def __init__(self, collection_name: str = "semantic_memory"):
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # -- Write ------------------------------------------------------------------

    def learn(self, concept: str, description: str, tags: list[str] | None = None) -> str:
        """Store a new semantic fact."""
        doc_id    = f"sem_{uuid.uuid4().hex[:8]}"
        embedding = embedder.embed_query(f"{concept}: {description}")
        self.collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[f"{concept}: {description}"],
            metadatas=[{
                "concept": concept,
                "tags":    ",".join(tags or []),
            }],
        )
        return f"Learned: '{concept}'"

    def update(self, concept: str, new_description: str) -> str:
        """Update an existing memory by concept name."""
        all_items = self.collection.get(include=["metadatas"])
        matching  = [
            id_ for id_, meta in zip(all_items["ids"], all_items["metadatas"])
            if meta.get("concept", "").lower() == concept.lower()
        ]
        if not matching:
            return self.learn(concept, new_description)
        # Delete old, add new
        self.collection.delete(ids=matching)
        return self.learn(concept, new_description)

    def forget(self, concept: str) -> str:
        """Remove all memories matching a concept."""
        all_items = self.collection.get(include=["metadatas"])
        matching  = [
            id_ for id_, meta in zip(all_items["ids"], all_items["metadatas"])
            if concept.lower() in meta.get("concept", "").lower()
        ]
        if matching:
            self.collection.delete(ids=matching)
            return f"Forgot {len(matching)} memories about '{concept}'"
        return f"No memories found for '{concept}'"

    # -- Read -------------------------------------------------------------------

    def recall(self, query: str, top_k: int = 5) -> list[dict]:
        """Retrieve top-k most relevant facts."""
        if self.collection.count() == 0:
            return []
        embedding = embedder.embed_query(query)
        res = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "fact":       doc,
                "concept":    meta.get("concept", ""),
                "tags":       meta.get("tags", "").split(","),
                "similarity": round(1 - dist, 3),
            }
            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    def recall_by_tag(self, tag: str) -> list[str]:
        """Filter memories by tag."""
        all_items = self.collection.get(include=["documents", "metadatas"])
        return [
            doc for doc, meta in zip(all_items["documents"], all_items["metadatas"])
            if tag in meta.get("tags", "").split(",")
        ]

    def recall_as_context(self, query: str, top_k: int = 5) -> str:
        facts = self.recall(query, top_k)
        if not facts:
            return "No relevant knowledge found."
        return "Relevant knowledge:\n" + "\n".join(
            f"• [{f['similarity']}] {f['fact']}" for f in facts
        )

    def count(self) -> int:
        return self.collection.count()


# --- Agent with Semantic Memory -----------------------------------------------

class KnowledgeAgent:
    """Agent that builds and queries a personal knowledge base."""

    def __init__(self):
        self.memory = SemanticMemory()

    def teach(self, concept: str, description: str, tags: list[str] | None = None):
        result = self.memory.learn(concept, description, tags)
        print(f"  [book] {result}")

    def ask(self, question: str) -> str:
        context = self.memory.recall_as_context(question)
        print(f"  [search] {context[:300]}")

        response = llm.invoke([
            SystemMessage(content=(
                "You are a knowledgeable assistant. "
                "Answer using the provided knowledge base context.\n\n" + context
            )),
            HumanMessage(content=question),
        ])
        return response.content


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 2 – Semantic Memory Demo")
    print("="*64)

    agent = KnowledgeAgent()

    print("\n[Phase 1: Building knowledge base]")
    knowledge = [
        ("ReAct pattern", "Interleaves Thought-Action-Observation for dynamic tool use", ["agent", "pattern"]),
        ("Plan-and-Execute", "Two-phase: planner creates steps, executor runs them", ["agent", "pattern"]),
        ("Reflexion", "Self-improvement loop: generate, critique, revise", ["agent", "pattern"]),
        ("LangGraph", "State machine framework for building agent workflows", ["framework", "langgraph"]),
        ("ChromaDB", "Open-source vector database for embedding storage", ["database", "vector"]),
        ("Gemini 2.0 Flash", "Google's fast multimodal LLM supporting tool use", ["llm", "google"]),
        ("MCP", "Model Context Protocol: standard for LLM-tool connectivity", ["protocol"]),
    ]
    for concept, desc, tags in knowledge:
        agent.teach(concept, desc, tags)

    print("\n[Phase 2: Knowledge retrieval]")
    questions = [
        "What agent patterns should I know about?",
        "What tools help with memory and storage?",
        "Tell me about LLMs available for my project.",
    ]
    for q in questions:
        print(f"\n> {q}")
        answer = agent.ask(q)
        print(f"  {answer[:300]}")

    print("\n[Phase 3: Updating knowledge]")
    agent.memory.update("Gemini 2.0 Flash", "Google's fast multimodal LLM; supports tool use, 1M context window")
    print("  Updated: Gemini 2.0 Flash description")

    print(f"\n  Total semantic memories: {agent.memory.count()}")

    print("\n[Phase 4: Tag-based retrieval]")
    pattern_facts = agent.memory.recall_by_tag("pattern")
    print("  Facts tagged 'pattern':")
    for f in pattern_facts:
        print(f"    • {f}")


if __name__ == "__main__":
    run_demo()
