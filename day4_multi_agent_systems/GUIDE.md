# Day 4 – Multi-Agent Systems: Code Guide

Complete reference for every import, function, and class across all Day 4 scripts.

---

## Common additions (all Day 4 LangGraph scripts)

All four scripts include the LangSmith tracing block and `CURRENT_YEAR` variable:
```python
from datetime import date
from langsmith import traceable

CURRENT_YEAR = date.today().year

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day4-<Topic>")
```
The main entry-point function (e.g., `run_supervisor`, `run_demo`) is decorated with `@traceable(name="...")` to create a named parent span in LangSmith.

---

## `01_supervisor_pattern.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `json` | stdlib | Parse supervisor's routing decision from LLM response |
| `date` | `datetime` | Dynamic `CURRENT_YEAR` |
| `Literal` | `typing` | Type annotation for the routing return value |
| `Annotated` | `typing` | Required wrapper for the `add_messages` reducer |
| `HumanMessage, SystemMessage, ToolMessage` | `langchain_core.messages` | Message types for the conversation |
| `tool` | `langchain_core.tools` | Decorator to create the `web_search` tool |
| `END, StateGraph` | `langgraph.graph` | Graph primitives |
| `add_messages` | `langgraph.graph.message` | Reducer: appends rather than replaces messages |
| `TypedDict` | `typing_extensions` | State schema |
| `traceable` | `langsmith` | LangSmith span decorator |

### State Schema
```python
class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
    next_worker: str
```
`next_worker` holds the supervisor's routing decision. It is read by the conditional edge function `route_supervisor`.

### Key Configuration

#### `SUPERVISOR_PROMPT`
Contains the list of available workers and instructions to return `{"next": "<worker>"}` JSON. The JSON extraction uses:
```python
start = raw.find("{")
end   = raw.rfind("}") + 1
data  = json.loads(raw[start:end])
```
This is robust to the LLM wrapping the JSON in prose text.

### Functions

#### `supervisor_node(state) → dict`
Calls the LLM with the full message history + supervisor prompt. Extracts the routing JSON. Returns `{"next_worker": worker_name}`. If JSON parsing fails, defaults to `"FINISH"`.

#### `researcher_node(state) → dict`
Has access to `researcher_llm` (bound to `web_search` tool). Runs a mini tool loop: calls `researcher_llm.invoke()`, executes any tool calls, makes a follow-up LLM call with observations. Returns the researcher's findings as a `HumanMessage` so the supervisor can see them.

#### `analyst_node(state) → dict`
No tools. Calls the plain `llm` with a system prompt for analysis. Returns findings as `HumanMessage`.

#### `writer_node(state) → dict`
No tools. Calls the plain `llm` with full context (research + analysis). Returns the formatted output.

#### `route_supervisor(state) → str`
Reads `state["next_worker"]`. Returns the worker name if it's in `WORKERS`, or `END`. This is the conditional edge function.

### Graph Topology
```
START → supervisor → route → researcher ──┐
                           → analyst    ──┤→ supervisor (loop)
                           → writer     ──┘
                           → END
```
Each worker routes back to `supervisor` via `add_edge(worker, "supervisor")`. The supervisor then decides the next step or `FINISH`.

---

## `02_debate_critique_topology.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `LLM, Agent, Crew, Process, Task` | `crewai` | Core CrewAI primitives |
| `BaseTool` | `crewai.tools` | Base class for custom tools |
| `BaseModel, Field` | `pydantic` | Tool input schemas |

### Key CrewAI Concepts Used

#### `context=[task_a, task_b]`
When a `Task` has `context`, CrewAI passes the outputs of those tasks as additional context to the agent handling the current task. This is the primary mechanism for data flow in sequential crews.

#### `Process.sequential`
Tasks run in the order they are listed in `Crew(tasks=[...])`. Each task's output is available to subsequent tasks via `context`.

### Functions

#### `run_adversarial_debate(question) → str`
Creates 3 agents (proponent, opponent, moderator) + 3 tasks. The moderator task has `context=[task_for, task_against]` so it receives both arguments before synthesising. Returns the moderator's balanced verdict.

#### `run_peer_review(topic) → str`
Creates 4 tasks: write → review → revise → edit. The `author` agent appears in both `write_task` and `revise_task` — the same agent can handle multiple tasks. Context chaining passes work forward through the pipeline.

### Agent Specialisation Pattern
Each agent has a role-specific `goal` and `backstory`. These are injected into the agent's system prompt by CrewAI:
- Proponent: `goal = "Make the strongest possible case IN FAVOUR of: {question}"`
- Critic: `backstory = "You are a demanding editor..."`
This prompt-based specialisation is what differentiates agents in CrewAI.

---

## `03_agent_communication.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `dataclass, field` | `dataclasses` | `AgentMessage` and `MessageBus` containers |
| `datetime` | `datetime` | Timestamps on messages |
| `Enum` | `enum` | `MessageType` enumeration |
| `Annotated` | `typing` | For `add_messages` reducer |
| `END, StateGraph` | `langgraph.graph` | Graph primitives |
| `add_messages` | `langgraph.graph.message` | Message reducer |
| `TypedDict` | `typing_extensions` | `Blackboard` state schema |

### Classes

#### `MessageType(str, Enum)`
Five message types: `TASK`, `RESULT`, `QUESTION`, `BROADCAST`, `ESCALATION`.
Inherits from both `str` and `Enum` so instances can be used as strings (e.g., `metadata["type"] = MessageType.RESULT` serialises cleanly).

#### `AgentMessage` (dataclass)
Communication envelope. Fields:
- `sender: str` — originating agent name
- `receiver: str` — target agent name or `"ALL"` for broadcasts
- `msg_type: MessageType` — categorises the communication
- `metadata: dict` — extensible key-value pairs
- `timestamp: str` — ISO format, set automatically via `field(default_factory=...)`

#### `MessageBus`
- `_messages: list[AgentMessage]` — append-only log
- `publish(msg)` — appends and prints the message
- `get_for(agent) → list` — filters by `receiver == agent` or `"ALL"`
- `get_by_type(msg_type) → list` — filters by message type (used for stats)
- `get_thread() → list[str]` — returns all messages as strings (audit trail)

### `Blackboard` State Schema
```python
class Blackboard(TypedDict):
    original_query, research_findings, analysis, draft_answer,
    final_answer, flags, messages
```
The blackboard is the LangGraph state — every node can read any field and write to any field. This is the "shared whiteboard" pattern where agents coordinate through state rather than direct calls.

### Functions

#### `research_agent_node(state) → dict`
Publishes a `BROADCAST` when starting, then a `RESULT` to the analyst when done. Calls Tavily. Stores findings in `state["research_findings"]`.

#### `analyst_agent_node(state) → dict`
Checks `state["flags"]` for `"NEEDS_EXPERT_REVIEW"` before proceeding — demonstrates how agents can check shared signals. Calls LLM to synthesise findings.

#### `writer_agent_node(state) → dict`
Reads all three upstream fields (`original_query`, `research_findings`, `analysis`) and produces `state["final_answer"]`.

---

## `04_runaway_agent_prevention.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `Counter` | `collections` | (Available, used in loop detection concept) |
| `dataclass, field` | `dataclasses` | `SafetyBudget` container |
| `time` | stdlib | Wall-clock timing |
| `Annotated` | `typing` | For `add_messages` reducer |
| `AIMessage, HumanMessage, ToolMessage` | `langchain_core.messages` | Message types |
| `tool` | `langchain_core.tools` | Tool decorator |
| `END, StateGraph` | `langgraph.graph` | Graph primitives |
| `add_messages` | `langgraph.graph.message` | Message reducer |
| `TypedDict` | `typing_extensions` | State schema |

### Classes

#### `SafetyBudget` (dataclass)
Central safety tracker. Combines four guardrails:

| Field | Default | Guardrail |
|---|---|---|
| `max_tool_calls` | 10 | Iteration budget |
| `max_total_tokens` | 50,000 | Token budget |
| `max_wall_seconds` | 120.0 | Time limit |
| `loop_threshold` | 3 | Repeat call detection |

- `record_tool_call(tool_name, args)` — increments counter, appends to `recent_calls` list (kept at max 10 items)
- `record_tokens(n)` — adds to token counter
- `elapsed() → float` — `time.time() - self.start_time`
- `is_loop() → bool` — returns `True` if the last `loop_threshold` entries in `recent_calls` are identical (detected via `len(set(recent)) == 1`)
- `status() → dict` — returns `{level, tool_calls, tokens, elapsed}` where `level` is `"GREEN"` / `"YELLOW"` / `"RED"`
- `should_stop() → (bool, str)` — checks all four conditions in order; returns `(True, reason)` on any violation

### Constants

#### `BLOCKED_PATTERNS: list[str]`
Patterns that trigger output validation failure: `"rm -rf"`, `"drop table"`, `"delete from"`, `"format c:"`, `"os.system"`, `"subprocess.run"`, `"__import__"`.

### Functions

#### `validate_output(text) → (bool, str)`
Case-insensitive scan of agent output for `BLOCKED_PATTERNS`. Returns `(False, reason)` if any pattern is found. Called before any side-effectful action.

#### `safe_search(query) → str`
`@tool` decorated. Calls `budget.should_stop()` before every execution. If the budget is exhausted, returns `"SAFETY_STOP: reason"` — the LLM reads this and stops calling tools.

#### `destructive_action(action) → str`
`@tool` decorated. Simulates a destructive operation. Prints a warning and calls `input()` to get human approval. Returns approval/denial string. Demonstrates **human-in-the-loop** as a tool-level guardrail.

### Graph Nodes

#### `agent_node(state) → dict`
Pre-check: calls `budget.should_stop()` before invoking the LLM. Validates LLM output with `validate_output()`. Sets `safety_status = "RED"` on any violation, which causes the conditional edge to route to `END`.

#### `should_continue(state) → str`
Returns `END` if `safety_status == "RED"`, `"tools"` if there are tool calls, or `END` for a clean final answer.

---

## Multi-Agent Patterns Summary

| Script | Pattern | Framework | Agents | Routing |
|---|---|---|---|---|
| `01` | Supervisor | LangGraph | 4 (supervisor + 3 workers) | LLM JSON decision |
| `02` | Debate + Peer Review | CrewAI | 3–4 per crew | `Process.sequential` |
| `03` | Typed Comms + Blackboard | LangGraph | 3 pipeline agents | Fixed sequential edges |
| `04` | Safety Guardrails | LangGraph | 1 guarded agent | `should_continue` function |

### When to Use Which Pattern

| Pattern | Use When |
|---|---|
| Supervisor | Tasks are heterogeneous; need dynamic routing based on content |
| Debate | High-stakes decisions; need adversarial pressure-testing |
| Peer Review | Content quality matters; iterative improvement needed |
| Typed Messages | Complex systems; need auditability and clear ownership |
| Blackboard | Shared state across many agents; no strict ordering |
| Safety Budget | Production deployment; cost/safety constraints are hard requirements |
