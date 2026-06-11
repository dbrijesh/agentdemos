"""
=============================================================
Day 5 – Agent Build Lab | Pipeline with Persistent Memory
Framework: LangGraph + ChromaDB + Gemini 2.0 Flash
=============================================================

Extension of the 3-agent pipeline with persistent memory:

  Memory layer added to each agent:
  +-------------+    +----------------------------------+
  | Orchestrator|◄--►| Short-term: conversation buffer  |
  |  Validator  |◄--►| Long-term:  ChromaDB vector store|
  | Quality Gate|◄--►| Episodic:   past pipeline runs   |
  +-------------+    +----------------------------------+

Benefits of adding memory
--------------------------
  • Avoids re-researching the same topics across sessions
  • Learns from past quality gate failures
  • Builds up domain knowledge over time
  • Provides conversation continuity for the user

This demo shows the memory-augmented orchestrator that:
  1. Checks if we already have an answer in memory before searching
  2. Stores all successful answers for future retrieval
  3. Tracks quality scores to improve over time
"""

import os
from datetime import datetime

import chromadb
from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day5-MemoryPipeline")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)
embedder = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

chroma_client = chromadb.PersistentClient(path="./chroma_pipeline_memory")


# --- Memory components --------------------------------------------------------

class PipelineMemory:
    """
    Persistent memory for the 3-agent pipeline.
    Stores successful answers, quality scores, and domain knowledge.
    """

    def __init__(self):
        self.answers    = chroma_client.get_or_create_collection("pipeline_answers")
        self.knowledge  = chroma_client.get_or_create_collection("domain_knowledge")

    def store_answer(self, query: str, answer: str, quality_score: int):
        """Store a successful pipeline answer."""
        embedding = embedder.embed_query(query)
        doc_id    = f"ans_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.answers.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[answer],
            metadatas=[{
                "query":         query,
                "quality_score": quality_score,
                "timestamp":     datetime.now().isoformat(),
            }],
        )
        print(f"  [save] Stored answer (score {quality_score}/10) in pipeline memory")

    def find_similar_answer(self, query: str, threshold: float = 0.85) -> dict | None:
        """Return a cached answer if a very similar query was answered before."""
        if self.answers.count() == 0:
            return None
        embedding = embedder.embed_query(query)
        results   = self.answers.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )
        if not results["documents"][0]:
            return None
        dist       = results["distances"][0][0]
        similarity = 1 - dist
        if similarity >= threshold:
            return {
                "answer":     results["documents"][0][0],
                "metadata":   results["metadatas"][0][0],
                "similarity": round(similarity, 3),
            }
        return None

    def learn_fact(self, fact: str, source: str = "pipeline"):
        """Store a domain fact for future retrieval."""
        if self.knowledge.count() < 1000:   # cap knowledge base
            embedding = embedder.embed_query(fact)
            self.knowledge.add(
                ids=[f"fact_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"],
                embeddings=[embedding],
                documents=[fact],
                metadatas=[{"source": source, "timestamp": datetime.now().isoformat()}],
            )

    def recall_facts(self, query: str, top_k: int = 5) -> str:
        """Retrieve relevant domain knowledge."""
        if self.knowledge.count() == 0:
            return ""
        embedding = embedder.embed_query(query)
        results   = self.knowledge.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.knowledge.count()),
            include=["documents"],
        )
        facts = results["documents"][0]
        if not facts:
            return ""
        return "Relevant knowledge:\n" + "\n".join(f"• {f}" for f in facts)

    def get_stats(self) -> dict:
        return {
            "cached_answers": self.answers.count(),
            "domain_facts":   self.knowledge.count(),
        }


memory = PipelineMemory()


# --- Memory-augmented search tool --------------------------------------------

@tool
def search_with_memory(query: str) -> str:
    """Search web + check memory cache for recent answers."""
    # Check memory first
    past_facts = memory.recall_facts(query)
    if past_facts:
        print(f"  [hint] Found {len(past_facts.splitlines())} relevant facts in memory")

    from tavily import TavilyClient
    try:
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=3)
        web_results = "\n\n".join(
            f"[{i+1}] {r['title']}\n{r['content'][:400]}"
            for i, r in enumerate(results.get("results", []))
        ) or "No web results."

        # Store individual facts for future retrieval
        for r in results.get("results", [])[:2]:
            memory.learn_fact(f"{r['title']}: {r['content'][:200]}", source="web_search")

        return (past_facts + "\n\n" if past_facts else "") + web_results
    except Exception as e:
        return (past_facts + "\n\n" if past_facts else "") + f"Web search error: {e}"


# --- Memory-augmented pipeline ------------------------------------------------

lc_tools  = [search_with_memory]
tool_map  = {t.name: t for t in lc_tools}
llm_tools = llm.bind_tools(lc_tools)


@traceable(name="PipelineWithMemory")
def run_memory_pipeline(query: str) -> str:
    """Full pipeline with memory — checks cache, runs agents, stores result."""
    print(f"\n{'='*64}")
    print(f"  Memory-Augmented Pipeline")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    print(f"\n  Memory stats: {memory.get_stats()}")

    # -- Cache check ----------------------------------------------------
    cached = memory.find_similar_answer(query)
    if cached:
        print(f"\n  [OK] Cache hit! (similarity: {cached['similarity']})")
        print(f"  Cached answer from {cached['metadata']['timestamp'][:10]}:")
        print(f"  Quality score: {cached['metadata']['quality_score']}/10")
        print(f"  {cached['answer'][:400]}")
        return cached["answer"]

    print("\n  Cache miss — running full pipeline...")

    # -- Orchestrator with ReAct ----------------------------------------
    print("\n[ORCHESTRATOR]")
    messages = [
        SystemMessage(content=(
            "You are a thorough research agent. "
            "Search the web, use cached knowledge, then write a complete answer."
        )),
        HumanMessage(content=query),
    ]
    draft = ""
    for _ in range(6):
        resp = llm_tools.invoke(messages)
        if not (hasattr(resp, "tool_calls") and resp.tool_calls):
            draft = resp.content
            break
        messages.append(resp)
        for tc in resp.tool_calls:
            obs = tool_map[tc["name"]].invoke(tc["args"])
            print(f"  -> {tc['name']}: {str(obs)[:150]}")
            messages.append(ToolMessage(content=str(obs), tool_call_id=tc["id"]))

    print(f"  Draft: {draft[:200]}")

    # -- Domain Validator -----------------------------------------------
    print("\n[DOMAIN VALIDATOR]")
    validation = llm.invoke([
        SystemMessage(content="Verify the key claims in this draft. Be concise."),
        HumanMessage(content=f"Query: {query}\nDraft: {draft}"),
    ]).content
    print(f"  Validation: {validation[:200]}")

    # -- Quality Gate ---------------------------------------------------
    print("\n[QUALITY GATE]")
    quality_resp = llm.invoke([
        SystemMessage(content="Score this answer 0-10. Just return: SCORE: N | PASS: yes/no | NOTE: ..."),
        HumanMessage(content=f"Query: {query}\nAnswer: {draft}"),
    ]).content
    print(f"  Quality: {quality_resp[:100]}")

    # Parse score
    score = 7   # default
    try:
        for part in quality_resp.split("|"):
            if "SCORE" in part:
                score = int("".join(c for c in part if c.isdigit()))
                break
    except Exception:
        pass

    # -- Store in memory ------------------------------------------------
    if score >= 6:
        memory.store_answer(query, draft, score)

    print(f"\n[OK] FINAL ANSWER (score {score}/10):\n{draft}")
    print(f"\n  Updated memory stats: {memory.get_stats()}")
    return draft


if __name__ == "__main__":
    # First run — will search the web
    run_memory_pipeline(
        f"What are the key architectural patterns for production LLM agents in {CURRENT_YEAR}?"
    )

    print("\n\n" + "-"*64)
    print("Running a similar query — should use cached knowledge...")
    print("-"*64)

    # Similar query — should leverage memory
    run_memory_pipeline(
        "What patterns should I use when building LLM agents for enterprise production?"
    )
