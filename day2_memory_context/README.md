# Day 2 – Memory & Context

> **Week 7: Agentic Systems & Multi-Agent** | Hexaware Training Program

## Topic Overview

Agents without memory are stateless chatbots. Day 2 covers how to give agents
persistent, meaningful memory — from simple conversation buffers to semantic
long-term stores.

---

## Memory Types

| Type | Storage | Scope | Use Case |
|---|---|---|---|
| **Short-term** | In-process list | Current session | Conversation context |
| **Long-term (Vector)** | ChromaDB / FAISS | Cross-session | Knowledge retrieval |
| **Episodic** | Timestamped events | Chronological history | "What happened at 3pm?" |
| **Semantic** | Embeddings + metadata | Concept similarity | "What do I know about X?" |

---

## Scripts

| File | Topic |
|---|---|
| `01_short_term_memory.py` | Conversation buffer with sliding window + token counting |
| `02_long_term_vector_store.py` | ChromaDB vector store with Gemini embeddings |
| `03_episodic_memory.py` | Timestamped event log with retrieval by time range |
| `04_semantic_memory.py` | Semantic memory search with embedding similarity |
| `05_context_window_management.py` | Token counting, trimming, and summarisation strategies |
| `06_langgraph_persistence.py` | LangGraph MemorySaver + SqliteSaver + time travel + multi-user |

---

## Setup

```bash
pip install -r requirements.txt
python 01_short_term_memory.py
# LangGraph persistence script also traces to LangSmith when LANGCHAIN_API_KEY is set
python 06_langgraph_persistence.py
```

---

## Key Concepts

### Short-term vs Long-term Memory

```
Short-term (Working Memory)        Long-term (Persistent Memory)
─────────────────────────────      ──────────────────────────────
• In-memory list of messages       • Stored on disk / vector DB
• Lost when process ends           • Survives restarts
• Fast, no lookup needed           • Requires retrieval step
• Limited by context window        • Unlimited capacity
• Best for: current conversation   • Best for: cross-session facts
```

### Episodic vs Semantic Memory

```
Episodic                           Semantic
──────────────────────────         ──────────────────────
• "I searched for X at 14:30"      • "The capital of France is Paris"
• Tied to specific events/times    • Timeless factual knowledge
• Ordered, chronological           • Indexed by concept/meaning
• Use: replay, debugging, audit    • Use: knowledge base, Q&A
```

### Context Window Management Strategies

1. **Sliding Window** – Keep the last N messages; drop oldest first
2. **Summarisation** – Compress old context into a summary before dropping
3. **Retrieval-Augmented** – Retrieve only relevant past messages
4. **Token Budget** – Track tokens, truncate when approaching limit
