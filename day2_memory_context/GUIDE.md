# Day 2 – Memory & Context: Code Guide

Complete reference for every import, function, and class across all Day 2 scripts.

---

## `01_short_term_memory.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `deque` | `collections` | Double-ended queue for the sliding window buffer |
| `tiktoken` | `tiktoken` | Tokeniser to count tokens before sending to the LLM |
| `AIMessage, HumanMessage, SystemMessage` | `langchain_core.messages` | Typed message wrappers for the conversation list |
| `ChatGoogleGenerativeAI` | `langchain_google_genai` | Gemini LLM wrapper |

### Functions

#### `count_tokens(text, model="gpt-4") → int`
Uses tiktoken's `cl100k_base` encoding (used by GPT-4 and a close approximation for Gemini). Returns the number of tokens in `text`. Used to decide when to trim the buffer.

#### `messages_token_count(messages) → int`
Sums `count_tokens(m.content)` across a list of messages. Gives the total token budget consumed by the history.

### Classes

#### `RawBufferMemory`
- `history: list` — grows without bound every turn
- `chat(user_input) → str` — appends `HumanMessage`, calls LLM, appends `AIMessage`
- `show_history()` — prints each message with its role
- **Risk:** will eventually exceed the context window in long sessions

#### `SlidingWindowMemory(window=5)`
- `pairs: deque(maxlen=window)` — a fixed-capacity deque; oldest pair is dropped automatically when full
- `_build_messages() → list` — reconstructs the flat message list from `[system] + [h, a, h, a, ...]`
- `chat(user_input) → str` — appends each new `(HumanMessage, AIMessage)` pair to the deque
- **Key insight:** `deque(maxlen=N)` silently drops the leftmost item when it reaches capacity

#### `TokenAwareMemory(max_tokens=2000)`
- `_trim()` — called after every response; drops oldest messages in pairs until token count is under budget
- `chat(user_input) → str` — builds messages as `[system] + history`, trims after response

#### `SummarizingMemory(summarize_after=6)`
- `summary: str` — running summary of older messages (accumulates across compressions)
- `recent: list` — the un-summarised tail of the conversation
- `_maybe_summarize()` — when `len(recent) >= summarize_after`, LLM-summarises the first half and prepends to `self.summary`
- `_build_system() → str` — injects `self.summary` into the system message so old context is preserved
- **Key insight:** semantic content is preserved even as exact messages are dropped

---

## `02_long_term_vector_store.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `chromadb` | `chromadb` | Vector database client |
| `GoogleGenerativeAIEmbeddings` | `langchain_google_genai` | Gemini `text-embedding-004` for creating embeddings |
| `datetime` | `datetime` | Generating unique document IDs and timestamps |

### Key Configuration
```python
chroma_client = chromadb.PersistentClient(path="./chroma_memory_db")
embedder = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
```
`PersistentClient` writes to disk so memories survive process restarts. `text-embedding-004` produces 768-dimensional vectors.

### Classes

#### `VectorStoreMemory(collection_name, top_k=3)`
- `collection` — ChromaDB collection with `{"hnsw:space": "cosine"}` for cosine similarity
- `remember(text, metadata) → str` — embeds `text`, generates a unique `doc_id`, calls `collection.add()`
- `recall(query) → list[dict]` — embeds `query`, calls `collection.query()`, returns list of `{text, metadata, similarity}`
- `recall_as_context(query) → str` — calls `recall()` and formats results as a context string for the LLM
- `forget_all()` — deletes and recreates the collection (used in tests)
- **Note:** `similarity = 1 - distance` because ChromaDB returns cosine *distance* (0 = identical), not similarity

#### `MemoryAgent`
- `learn(fact) → None` — explicitly stores a fact via `self.memory.remember()`
- `chat(user_input) → str` — retrieves relevant memories → injects as system context → LLM call → stores the exchange

---

## `03_episodic_memory.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `uuid` | stdlib | Generates unique episode IDs |
| `datetime, timedelta` | `datetime` | Timestamps and time-range filtering |
| `chromadb` | `chromadb` | Persistent vector store for episode data |
| `GoogleGenerativeAIEmbeddings` | `langchain_google_genai` | Embeds episode text for semantic search |

### Classes

#### `EpisodicMemory(collection_name)`
- `record(content, event_type, session_id, extra_metadata) → str` — stores an episode with full metadata including `unix_time` (float) for range queries
- `recall_by_time_range(start, end, limit) → list[dict]` — fetches ALL documents, then filters by `datetime.fromisoformat(meta["timestamp"])`. Sorted chronologically.
- `recall_by_similarity(query, top_k) → list[dict]` — semantic search via embedding comparison
- `recall_by_session(session_id) → list[dict]` — fetches all, filters by `session_id`, sorts by timestamp
- `count() → int` — returns total stored episodes

**Why store `unix_time` as a float?** ChromaDB's metadata filter API supports numeric range queries (`{"unix_time": {"$gte": start_ts}}`), which is more efficient than fetching all records and filtering in Python. The current implementation uses Python-side filtering for simplicity.

#### `EpisodicAgent`
- `session_id` — unique ID per instantiation, used to tag all episodes from this session
- `chat(user_input) → str` — records the user message, retrieves similar past episodes, builds context, calls LLM, records the response

---

## `04_semantic_memory.py`

### Imports
Same as `03` — `chromadb`, `GoogleGenerativeAIEmbeddings`, `uuid`, `datetime`.

### Classes

#### `SemanticMemory(collection_name)`
Full CRUD for a concept knowledge base:

- `learn(concept, description, tags) → str` — stores `"concept: description"` as the document text; tags stored in metadata as a comma-separated string
- `update(concept, new_description) → str` — searches for existing entries by `concept` name in metadata, deletes them, then calls `learn()` again
- `forget(concept) → str` — deletes all entries where `meta["concept"].lower()` matches
- `recall(query, top_k) → list[dict]` — semantic search, returns `{fact, concept, tags, similarity}`
- `recall_by_tag(tag) → list[str]` — fetches all documents, filters by `tag in meta["tags"].split(",")`
- `recall_as_context(query) → str` — formatted string for LLM injection

#### `KnowledgeAgent`
- `teach(concept, description, tags)` — delegates to `memory.learn()`
- `ask(question) → str` — calls `memory.recall_as_context(question)`, injects into system message, calls LLM

---

## `05_context_window_management.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `tiktoken` | `tiktoken` | Token counting (approximation for Gemini) |
| `dataclass, field` | `dataclasses` | Clean class definitions without boilerplate |
| `Literal` | `typing` | Type annotation for the strategy type string |

### Functions

#### `count_tokens(text) → int`
Uses `cl100k_base` encoding. Returns token count.

#### `messages_tokens(messages) → int`
Sums token counts across a list of LangChain messages.

#### `format_token_report(messages, budget) → str`
Generates a visual bar chart: `Tokens: 1,234/4,000 [████████░░░░░░░░░░░░] 30.9%`

#### `recommend_strategy(message_count, avg_tokens_per_msg, context_limit) → dict`
Decision function returning the optimal strategy based on total projected tokens:
- `< 20%` of limit → `raw_buffer` (no management needed)
- `20–60%` → `sliding_window`
- `60–90%` → `summarise`
- `> 90%` → `retrieval_augmented`

### Classes

#### `TruncatingBuffer(budget=4000)`
- `_trim()` — removes the two oldest messages (one human + one AI) until token count is under budget. Preserves pairs by always dropping 2 at a time.
- `chat(user_input) → str` — calls LLM then trims

#### `SummarisationBuffer(budget=3000, threshold=2000)`
- `summary: str` — running compressed summary
- `recent: list` — un-summarised messages
- `_maybe_summarise()` — triggers when `messages_tokens(recent) >= threshold`; LLM-compresses the first half of `recent` and appends to `self.summary`
- `_build_system() → str` — injects summary into system message

---

## `06_langgraph_persistence.py` — LangGraph Memory Persistence

### Imports
| Import | From | Purpose |
|---|---|---|
| `MemorySaver` | `langgraph.checkpoint.memory` | In-memory checkpointer (non-persistent, for testing) |
| `SqliteSaver` | `langgraph.checkpoint.sqlite` | SQLite-backed checkpointer (persists to disk) |
| `StateGraph, END` | `langgraph.graph` | Graph builder |
| `add_messages` | `langgraph.graph.message` | Message list reducer |
| `traceable` | `langsmith` | LangSmith span decorator |

### LangSmith Tracing
```python
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day2-Persistence")
```
When enabled, every `graph.invoke()` call across all five demos emits a trace to LangSmith showing the full message sequence and checkpoint saves. Each `thread_id` appears as a separate sub-run.

### Core Concept: Checkpointers
A checkpointer is attached to a compiled graph. After every node execution, the full state is saved to the checkpointer's store. This enables:
- **Session continuity** — resume a conversation after a restart
- **Multi-user** — separate state per `thread_id`
- **Time travel** — rollback to any previous state

### Key Pattern
```python
with SqliteSaver.from_conn_string("./memory.db") as checkpointer:
    graph = builder.compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "user_alice"}}
    graph.invoke(state, config)   # first turn
    graph.invoke(state2, config)  # continues same thread
```

### Functions

#### `make_graph(checkpointer) → CompiledGraph`
Builds and compiles a simple chat graph. The graph has one node (`chat_node`) that calls the LLM with the accumulated message history.

#### `chat_node(state) → dict`
Calls `llm.invoke(state["messages"])`. Returns `{"messages": [response]}`. The checkpointer saves state after this node completes.

#### `demo_memory_saver()` 
Shows `MemorySaver` with two separate `thread_id` values running in parallel without state bleed.

#### `demo_sqlite_saver()`
Shows `SqliteSaver` across simulated restarts. The graph "forgets" it ran before, but the checkpointer restores the conversation history.

#### `demo_time_travel()`
Shows how to list all checkpoints for a thread and replay from a specific one using `checkpoint_id`.

#### `demo_multi_user()`
Runs three users simultaneously against the same graph. Each has an isolated state because they use different `thread_id` values.

---

## Memory Architecture Summary

```
                    ┌─────────────────────────────────────────┐
                    │           Memory Hierarchy              │
                    │                                         │
  Fast, volatile ──►│  Short-term (list)    01_short_term    │
                    │  Sliding window                         │
                    │  Token-aware                            │
                    │  Summarising                            │
                    │                                         │
                    │  LangGraph state     06_langgraph       │◄── New
                    │  MemorySaver (RAM)                      │
                    │  SqliteSaver (disk)                     │
                    │                                         │
  Persistent ──────►│  Vector store        02_long_term      │
                    │  Episodic            03_episodic        │
                    │  Semantic            04_semantic        │
                    │                                         │
  Managed ─────────►│  Context strategies  05_context_window │
                    └─────────────────────────────────────────┘
```

| Script | Storage | Scope | Retrieval |
|---|---|---|---|
| `01` Sliding window | RAM | Session | By recency |
| `01` Summarising | RAM | Session | Summary always present |
| `02` Vector store | ChromaDB | Cross-session | Semantic similarity |
| `03` Episodic | ChromaDB | Cross-session | Time range or similarity |
| `04` Semantic | ChromaDB | Cross-session | Concept tag or similarity |
| `05` Context advisor | N/A | Analysis tool | N/A |
| `06` LangGraph | RAM or SQLite | Session or cross-session | Checkpoint / thread_id |
