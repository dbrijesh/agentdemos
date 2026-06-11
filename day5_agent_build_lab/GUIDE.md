# Day 5 – Agent Build Lab: Code Guide

Complete reference for every import, function, and class across all Day 5 scripts.

---

## Common additions (both Day 5 scripts)

Both scripts include the LangSmith tracing block and `CURRENT_YEAR` variable:
```python
from datetime import date
from langsmith import traceable

CURRENT_YEAR = date.today().year

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day5-Pipeline")  # or -MemoryPipeline
```
`run_pipeline` and `run_memory_pipeline` are each decorated with `@traceable(name="...")`. In LangSmith this creates a tree: the `@traceable` span wraps all LangGraph node spans beneath it, giving you a full view of the orchestrator→validator→quality-gate flow.

---

## `01_three_agent_pipeline.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `json` | stdlib | Parsing structured LLM outputs |
| `os`, `date` | stdlib | API key access + dynamic year |
| `Annotated` | `typing` | Required for `add_messages` reducer |
| `requests` | `requests` | Pushover HTTP call in `send_notification` tool |
| `AIMessage, HumanMessage, SystemMessage, ToolMessage` | `langchain_core.messages` | All message types used across nodes |
| `tool` | `langchain_core.tools` | `@tool` decorator for `search_web` and `send_notification` |
| `ChatGoogleGenerativeAI` | `langchain_google_genai` | Gemini 2.5 Flash |
| `END, StateGraph` | `langgraph.graph` | Graph builder |
| `add_messages` | `langgraph.graph.message` | Appending message reducer |
| `BaseModel, Field` | `pydantic` | `ValidationReport` and `QualityReport` schemas |
| `TypedDict` | `typing_extensions` | `PipelineState` schema |
| `traceable` | `langsmith` | LangSmith span decorator |

### Structured Output Schemas

#### `ValidationReport(BaseModel)`
Used with `llm.with_structured_output(ValidationReport)`:
- `is_valid: bool` — True if major claims are supported
- `issues: list[str]` — unsupported or questionable claims
- `recommendations: list[str]` — specific improvements needed

#### `QualityReport(BaseModel)`
Used with `llm.with_structured_output(QualityReport)`:
- `score: int` — 0–10 quality rating
- `pass_gate: bool` — True if `score >= 7` and no critical issues
- `issues: list[str]` — problems found
- `improvements: list[str]` — optional enhancements

### State Schema

```python
class PipelineState(TypedDict):
    query:          str          # original user request
    plan:           list[str]    # orchestrator's decomposed steps
    research:       str          # raw findings from web search
    draft:          str          # orchestrator's answer
    validation:     str          # validator's fact-check report
    quality_report: str          # quality gate's assessment
    final_answer:   str          # approved output (empty if rejected)
    iteration:      int          # loop counter (prevents runaway)
    messages:       list         # full conversation trace
```

### Constants
| Name | Value | Purpose |
|---|---|---|
| `MAX_ITERATIONS` | `3` | Maximum orchestrator retry cycles before accepting imperfect answer |

### Functions

#### `orchestrator_node(state) → dict`
The most complex node. Runs two phases:

**Phase 1 — Planning:**
Calls `llm.invoke(f"Break this into 3-5 research steps:\n{query}{prior_issues}")` to get a plan. `prior_issues` is built from `state["validation"]` and `state["quality_report"]` if this is a retry iteration.

**Phase 2 — ReAct research loop:**
Maintains a local `messages` list. Loops up to 6 times:
- Calls `llm_tools.invoke(messages)` (LLM bound to search + notify tools)
- If no tool calls → `draft = resp.content`, break
- If tool calls → execute each via `tool_map[tc["name"]].invoke(tc["args"])`, append `ToolMessage`

Returns: `{plan, research, draft, iteration: iteration+1, messages: [HumanMessage(draft)]}`

#### `validator_node(state) → dict`
Fact-checker node:
1. Runs a mini tool loop to search and verify specific claims from the draft
2. Calls `llm.with_structured_output(ValidationReport)` on the fact-check results
3. Formats validation as a human-readable string stored in `state["validation"]`

#### `quality_gate_node(state) → dict`
Final checkpoint:
1. Calls `llm.with_structured_output(QualityReport)` with query + draft + validation
2. If `report.pass_gate == True`:
   - Calls `send_notification` tool to alert the user
   - Sets `state["final_answer"] = state["draft"]`
3. If `report.pass_gate == False`:
   - Sets `state["final_answer"] = ""` (signals retry needed)

#### `route_after_quality_gate(state) → str`
Routing function for the conditional edge after quality_gate:
- `final_answer` is set → return `END`
- `iteration >= MAX_ITERATIONS` → return `END` (accept with warning)
- Otherwise → return `"orchestrator"` (trigger another iteration with feedback)

### Graph Topology
```
START → orchestrator → validator → quality_gate
                              ↑              │
                              │    FAIL       │  PASS
                              └──────────────┘      │
                                                     ▼
                                                    END
```
The retry loop is: quality_gate → orchestrator → validator → quality_gate (up to `MAX_ITERATIONS` times).

---

## `02_pipeline_with_memory.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `datetime` | `datetime` | Unique document IDs and timestamps |
| `chromadb` | `chromadb` | Persistent vector database |
| `GoogleGenerativeAIEmbeddings` | `langchain_google_genai` | Gemini `text-embedding-004` |
| `HumanMessage, SystemMessage, ToolMessage` | `langchain_core.messages` | Messages for ReAct loop |
| `tool` | `langchain_core.tools` | `@tool` decorator for `search_with_memory` |

### Classes

#### `PipelineMemory`
Manages two ChromaDB collections:
- `self.answers` — stores complete Q&A pairs with quality scores
- `self.knowledge` — stores domain facts extracted from web searches

**Methods:**

##### `store_answer(query, answer, quality_score)`
Embeds the `query` text (not the answer), stores the answer document. The query embedding is used for retrieval — you search by asking a similar question.

##### `find_similar_answer(query, threshold=0.85) → dict | None`
Retrieves the top-1 most similar past answer. Returns `None` if:
- No answers stored
- Best similarity `< threshold` (0.85 is a high bar — only returns cache hits for nearly identical questions)

##### `learn_fact(fact, source)`
Caps at 1,000 facts (`if self.knowledge.count() < 1000`) to prevent unbounded growth. Stores extracted facts from web search results.

##### `recall_facts(query, top_k=5) → str`
Returns top-k relevant facts as a formatted string. Used to augment web search results with previously learned knowledge.

##### `get_stats() → dict`
Returns `{"cached_answers": N, "domain_facts": M}` for monitoring.

### Functions

#### `search_with_memory(query) → str`
`@tool` decorated. **Augmented search pipeline:**
1. Calls `memory.recall_facts(query)` to get relevant prior knowledge
2. Calls Tavily for fresh web results
3. Stores new article snippets back into memory via `memory.learn_fact()`
4. Returns `prior_knowledge + web_results` combined

This creates a **flywheel**: each search enriches the knowledge base, making future searches better.

#### `run_memory_pipeline(query) → str`
Full pipeline with cache check:
1. Prints current memory stats
2. Calls `memory.find_similar_answer(query)` — if hit, returns immediately (no LLM calls!)
3. If cache miss: runs orchestrator (ReAct) → validator → quality gate
4. If `score >= 6`: stores in memory for future queries
5. Returns final answer

---

## Week 7 Concept Map

| Day | Script(s) | Core Concepts |
|---|---|---|
| 1 | `07_plan_execute_langgraph.py` | Plan → Execute loop via LangGraph conditional edge |
| 1 | `11_reflexion_langgraph.py` | Reflexion loop: generate → critique → revise |
| 2 | `02_long_term_vector_store.py` | ChromaDB + embeddings for cross-session memory |
| 2 | `06_langgraph_persistence.py` | Checkpointer: thread_id, time travel, resumption |
| 3 | `04_failure_retry_design.py` | Tenacity retry + circuit breaker + timeout |
| 4 | `01_supervisor_pattern.py` | LangGraph supervisor with dynamic routing |
| 4 | `04_runaway_agent_prevention.py` | Safety budget + loop detection |
| 5 | `01_three_agent_pipeline.py` | **Full integration**: all patterns combined |
| 5 | `02_pipeline_with_memory.py` | Pipeline + ChromaDB caching (cache hit = 0 LLM calls) |

---

## Reading the Pipeline State at Runtime

```python
# After graph.invoke(), inspect what happened:
state = graph.invoke({...})

print(state["iteration"])          # How many retry cycles ran
print(state["validation"])         # What the validator found
print(state["quality_report"])     # Quality gate's assessment
print(len(state["messages"]))      # Total messages in trace

# Stream node-by-node (LangGraph streaming):
for event in graph.stream(initial_state):
    node_name = list(event.keys())[0]
    print(f"Node '{node_name}' completed")
```

---

## Extending the Pipeline

| Goal | How |
|---|---|
| Add a 4th agent (e.g., Formatter) | Add `builder.add_node("formatter", ...)`, wire after quality_gate |
| Require human approval | Add `input()` call in quality_gate or a new human_review node |
| Parallel research | Use `Send` API in LangGraph to fan out to multiple researcher nodes |
| Persistent state between runs | Add a `SqliteSaver` checkpointer to `builder.compile(checkpointer=...)` |
| Cost tracking | Add token counting in each node; accumulate in state |
