# Day 1 – Agent Architecture: Code Guide

Complete reference for every import, function, and class across all Day 1 scripts.

---

## Common Additions (all scripts)

Every script in Day 1 includes three shared setup elements added after `load_dotenv()`:

### LangSmith Tracing Block
```python
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-<Pattern>")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")
```
LangGraph and LangChain runs are traced automatically when `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are set in `.env`. No code changes to the graph itself are needed.

### Dynamic Year
```python
from datetime import date
CURRENT_YEAR = date.today().year
```
Query strings in `if __name__ == "__main__"` blocks use `{CURRENT_YEAR}` instead of a hardcoded year, so scripts stay accurate across years.

### LangSmith Decorator
```python
from langsmith import traceable

@traceable(name="ReAct-LangGraph")   # example — name varies per file
def react_agent(query: str) -> str:
    ...
```
Creates a named parent span in LangSmith so each agent invocation is visible as a discrete trace.

---

## `tools.py` — Shared Tool Definitions

### Imports
| Import | From | Purpose |
|---|---|---|
| `os` | stdlib | Read environment variables |
| `requests` | `requests` | HTTP calls to Pushover API |
| `load_dotenv` | `dotenv` | Load `.env` file into `os.environ` |

### Functions

#### `search_web(query, max_results=3) → str`
Calls the Tavily search API. Returns a newline-separated string of `[N] Title\nContent` snippets. Returns `"No results found."` on empty results. Never raises — caller-safe.

#### `send_notification(title, message) → str`
POSTs to `https://api.pushover.net/1/messages.json` using `PUSHOVER_APP_TOKEN` and `PUSHOVER_USER_KEY` from env. Returns a success or failure string. 10-second timeout.

#### `get_langchain_tools() → list`
Creates and returns LangChain `@tool`-decorated wrappers around `search_web` and `send_notification`. Required because LangChain agents need tools wrapped in its `BaseTool` interface.

### Constants
| Name | Type | Purpose |
|---|---|---|
| `OPENAI_TOOLS` | `list[dict]` | OpenAI-format function schemas for both tools |
| `TOOL_MAP` | `dict[str, callable]` | Maps tool name string → raw Python function for dispatch |

---

## `01_react_openai_sdk.py` — ReAct / Raw OpenAI SDK

### Imports
| Import | From | Purpose |
|---|---|---|
| `json` | stdlib | Parse `tool_call.function.arguments` (always a JSON string) |
| `os` | stdlib | Read `GOOGLE_API_KEY` |
| `OpenAI` | `openai` | Client pointed at Gemini's OpenAI-compatible endpoint |
| `load_dotenv` | `dotenv` | Load `.env` |
| `OPENAI_TOOLS, TOOL_MAP` | `tools` | Tool schemas + dispatch map |

### Key Configuration
```python
client = OpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = "gemini-2.5-flash"
```

### Functions

#### `react_agent(query, max_steps=8) → str`
Manual ReAct loop — the loop is fully visible in code:
1. `client.chat.completions.create(tools=OPENAI_TOOLS, tool_choice="auto")`
2. No `tool_calls` → final answer, return
3. Tool calls → parse `json.loads(tc.function.arguments)`, dispatch via `TOOL_MAP`, append `ToolMessage`
4. Repeat up to `max_steps`

---

## `02_react_langchain.py` — ReAct / LangChain + LangGraph prebuilt

### Imports
| Import | From | Purpose |
|---|---|---|
| `os`, `date` | stdlib | Env vars + dynamic year |
| `warnings` | stdlib | Suppress `DeprecationWarning` from LangChain migration noise |
| `create_react_agent` | `langgraph.prebuilt` | Builds the ReAct graph automatically (replaces removed `AgentExecutor`) |
| `HumanMessage` | `langchain_core.messages` | Wraps the initial user query |
| `ChatGoogleGenerativeAI` | `langchain_google_genai` | Gemini LLM wrapper |
| `traceable` | `langsmith` | LangSmith span decorator |
| `get_langchain_tools` | `tools` | Returns `@tool`-decorated LangChain tools |

### Why `create_react_agent` instead of `AgentExecutor`
`AgentExecutor` was removed in LangChain 1.3+. `langgraph.prebuilt.create_react_agent` is the official replacement — it builds the same `START → llm → tools → llm` loop as a LangGraph state machine internally.

### Key Configuration
```python
agent = create_react_agent(llm, tools, prompt=SYSTEM)
```
The `prompt` parameter accepts a string (converted to `SystemMessage`) or a `SystemMessage` object. It is prepended to every LLM call in the loop.

### Functions

#### `_extract_text(content) → str`
Normalises LLM output: `langchain-google-genai` sometimes returns content as a list of `{"type": "text", "text": "..."}` dicts rather than a plain string. This helper handles both cases.

#### `react_agent(query) → str`
Calls `agent.invoke({"messages": [HumanMessage(content=query)]})`. Iterates `result["messages"]` to print the tool-call trace, then returns the last message's text content.

---

## `03_react_langgraph.py` — ReAct / LangGraph (explicit state machine)

### Imports
| Import | From | Purpose |
|---|---|---|
| `Annotated` | `typing` | Type annotation for the `add_messages` reducer |
| `HumanMessage`, `SystemMessage`, `ToolMessage` | `langchain_core.messages` | Message wrappers |
| `END, StateGraph` | `langgraph.graph` | Graph builder and terminal sentinel |
| `add_messages` | `langgraph.graph.message` | Reducer: appends (not replaces) messages |
| `TypedDict` | `typing_extensions` | State schema definition |

### State Schema
```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
```
`add_messages` is a **reducer**: on state merge, messages are appended rather than overwritten. This is what accumulates the full conversation trace.

### System Prompt with Date
```python
SYSTEM = (
    f"Today's date is {date.today().strftime('%B %d, %Y')}. "
    "Your training data ends in early 2024, so anything after that MUST be looked up..."
)
```
Injecting the current date is essential — without it the model refuses to search for "recent" events because it believes the current year is still 2024.

### Functions

#### `llm_node(state) → dict`
Prepends `SystemMessage(content=SYSTEM)` to `state["messages"]` before calling the LLM. The LLM was bound to tools with `.bind_tools(lc_tools)`, so it may return `AIMessage` with `.tool_calls`.

#### `tool_node(state) → dict`
Reads `tool_calls` from the last `AIMessage`. For each, calls `tool_map[fn].invoke(args)` and creates a `ToolMessage`. Returns `{"messages": tool_messages}`.

#### `should_continue(state) → str`
Routing function. Returns `"tools"` if the last message has tool calls, else `END`.

#### `react_agent(query) → str`
Calls `graph.invoke({"messages": [HumanMessage(content=query)]})`. Returns last message text via `_extract_text()`.

### Graph Topology
```
START → llm_node → should_continue?
                       ├── tool_calls → tool_node → llm_node (loop)
                       └── no tools  → END
```

---

## `04_react_openai_agents_sdk.py` — ReAct / OpenAI Agents SDK

### Imports
| Import | From | Purpose |
|---|---|---|
| `AsyncOpenAI` | `openai` | Async client configured for Gemini's endpoint |
| `Agent` | `agents` | Combines model + instructions + tools into one object |
| `Runner` | `agents` | Drives the agent loop; `.run_sync()` blocks until completion |
| `function_tool` | `agents` | Decorator that auto-generates JSON schema from type hints + docstring |
| `set_default_openai_client` | `agents` | Points the SDK at Gemini instead of OpenAI |
| `set_default_openai_api` | `agents` | Sets `"chat_completions"` mode (Gemini doesn't support responses API) |
| `set_tracing_disabled` | `agents` | Disables OpenAI's own tracer; LangSmith is used instead |

### Key Configuration
```python
_gemini_client = AsyncOpenAI(
    api_key=os.getenv("GOOGLE_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
set_default_openai_client(_gemini_client)
set_default_openai_api("chat_completions")
set_tracing_disabled(True)
```

### Tool Definition Pattern
```python
@function_tool
def search_web(query: str, max_results: int = 3) -> str:
    """Search the web for current, real-time information using Tavily."""
    ...
```
`@function_tool` reads the type hints to build the JSON schema automatically and uses the docstring as the tool description. No manual dict needed.

### Functions

#### `react_agent(query) → str`
Calls `Runner.run_sync(react_research_agent, query)`. Iterates `result.new_items` to print the trace:
- `item.type == "tool_call_item"` → `item.raw_item.name` and `item.raw_item.arguments`
- `item.type == "tool_call_output_item"` → `item.output`

### Contrast with `01_react_openai_sdk.py`
| | Raw OpenAI SDK | OpenAI Agents SDK |
|---|---|---|
| Loop | Manual `for step in range(...)` | `Runner` handles automatically |
| Tools | Hand-written dict schemas | `@function_tool` generates schema |
| Trace | Print in loop body | `result.new_items` |

---

## `05_plan_execute_openai_sdk.py` — Plan-and-Execute / OpenAI SDK

### Functions

#### `plan(query) → list[str]`
Single LLM call with `response_format={"type": "json_object"}`. Handles both `[...]` and `{"steps": [...]}` JSON shapes returned by the model.

#### `execute_step(step, context) → str`
Mini ReAct loop (up to 4 tool calls). `context` (accumulated prior step results) is injected into the system prompt.

#### `synthesize(query, steps, results) → str`
Combines all step results into a coherent final answer in a single LLM call.

#### `plan_execute_agent(query) → str`
Orchestrates: `plan` → loop `execute_step` → `synthesize`.

---

## `06_plan_execute_langchain.py` — Plan-and-Execute / LangChain

### Classes

#### `Plan(BaseModel)`
`steps: list[str]`. Used with `llm.with_structured_output(Plan)` so the planner returns a typed object rather than raw text.

### Key Patterns

#### `planner_chain`
```python
planner_prompt | llm.with_structured_output(Plan)
```

#### `synthesizer_chain`
```python
synth_prompt | llm | StrOutputParser()
```
`StrOutputParser` extracts `.content` from `AIMessage` — idiomatic LCEL.

### Functions

#### `plan_execute_agent(query) → str`
`planner_chain.invoke()` → loop `exec_executor.invoke()` → `synthesizer_chain.invoke()`.

---

## `07_plan_execute_langgraph.py` — Plan-and-Execute / LangGraph

### State Schema
```python
class PlanExecState(TypedDict):
    query, plan, current_step, step_results, final_answer
```
Domain-specific fields (not a generic messages list) because each stage writes to a named slot.

### Functions

#### `plan_node(state) → dict`
`llm.with_structured_output(Plan)` → returns `{plan: steps, current_step: 0, step_results: []}`.

#### `execute_node(state) → dict`
Reads `state["current_step"]` index, runs mini tool loop, returns `{step_results: updated, current_step: idx+1}`.

#### `synthesize_node(state) → dict`
Returns `{final_answer: text}`.

#### `route_after_execute(state) → str`
Returns `"execute"` while `current_step < len(plan)`, else `"synthesize"`. Creates the loop.

### Graph Topology
```
START → plan → execute ─┐ more steps?
                 ↑       │
                 └───────┘
                         │ done
                         ↓
                     synthesize → END
```

---

## `08_plan_execute_openai_agents_sdk.py` — Plan-and-Execute / OpenAI Agents SDK

Three specialised `Agent` instances, manually orchestrated via `Runner.run_sync()` calls.

### Structured Output Schema
```python
class ExecutionPlan(BaseModel):
    steps:     list[str]  # ordered research steps
    rationale: str        # one-sentence strategy summary
```
Passed as `output_type=ExecutionPlan` to `planner_agent`. `result.final_output` is then an `ExecutionPlan` object — no JSON parsing needed.

### Agents
| Agent | `output_type` | Tools | Role |
|---|---|---|---|
| `planner_agent` | `ExecutionPlan` | None | Decomposes query into ordered steps |
| `executor_agent` | `str` (plain) | `search_web` | Executes one step; returns findings |
| `synthesizer_agent` | `str` (plain) | `send_notification` | Combines all results; notifies user |

### Functions

#### `plan_execute_agent(query) → str`
Three phases:
1. `Runner.run_sync(planner_agent, query)` → `plan: ExecutionPlan`
2. Loop `Runner.run_sync(executor_agent, step)` for each step in `plan.steps`
3. `Runner.run_sync(synthesizer_agent, synthesis_input)` where `synthesis_input` bundles query + plan + all step results

### Contrast with `07_plan_execute_langgraph.py`
| | LangGraph | OpenAI Agents SDK |
|---|---|---|
| Orchestration | Explicit graph nodes + edges | Sequential `Runner.run_sync()` calls |
| State | `TypedDict` blackboard | Python variables between calls |
| Structured plan | `.with_structured_output()` | `output_type=` on Agent |
| Visibility | State at each node | `result.new_items` per agent |

---

## `09_reflexion_openai_sdk.py` — Reflexion / OpenAI SDK

### Constants
| Name | Value | Purpose |
|---|---|---|
| `QUALITY_THRESHOLD` | `8` | Stop when score reaches this |
| `MAX_ROUNDS` | `4` | Hard cap on critique-revise cycles |

### Functions

#### `generate(query) → str`
Initial draft with a mini ReAct search loop.

#### `critique(query, draft) → dict`
Returns `{"score": int, "feedback": str}` via `response_format={"type": "json_object"}`.

#### `revise(query, draft, feedback) → str`
Rewrites the draft addressing the critique.

#### `reflexion_agent(query) → str`
`generate` → loop `critique` (if score < threshold: `revise`) → return final draft.

---

## `10_reflexion_langchain.py` — Reflexion / LangChain

### Classes

#### `Critique(BaseModel)`
`score: int`, `feedback: str`. Used via `critic_prompt | llm.with_structured_output(Critique)`.

### Key Pattern
Two separate agent executors for generator and revisor — same LLM and tools but different system prompts demonstrating prompt-based specialisation.

---

## `11_reflexion_langgraph.py` — Reflexion / LangGraph

### State Schema
```python
class ReflexionState(TypedDict):
    query, draft, critique, score, round, final_answer
```

### Nodes
| Node | Reads | Writes |
|---|---|---|
| `generate_node` | `query` | `draft` |
| `critique_node` | `query`, `draft` | `score`, `critique` |
| `revise_node` | `query`, `draft`, `critique` | `draft`, `round` |
| `accept_node` | `draft` | `final_answer` |

#### `route_after_critique(state) → str`
Returns `"accept"` if `score >= QUALITY_THRESHOLD` **or** `round >= MAX_ROUNDS`. Otherwise `"revise"`.

### Graph Topology
```
START → generate → critique ─── score >= threshold ──→ accept → END
                       │
                   score < threshold
                       │
                    revise ──────────────────────────→ critique (loop)
```

---

## `12_reflexion_openai_agents_sdk.py` — Reflexion / OpenAI Agents SDK

Two specialised agents in a manually driven generate→critique→revise loop.

### Structured Critique Schema
```python
class Critique(BaseModel):
    score:       int        # 0–10 quality score
    strengths:   list[str]  # what the draft does well
    weaknesses:  list[str]  # specific gaps or inaccuracies
    suggestions: list[str]  # concrete improvements for next draft
```
Passed as `output_type=Critique` to `critic_agent`. Richer than a simple score+feedback pair.

### Agents
| Agent | `output_type` | Tools | Role |
|---|---|---|---|
| `generator_agent` | `str` | `search_web` | Writes draft; searches for evidence; revises when given prior feedback |
| `critic_agent` | `Critique` | None | Scores and gives structured feedback |

### Functions

#### `reflexion_agent(query) → str`
```
for round in range(1, MAX_ROUNDS + 1):
    gen_prompt  = query  (round 1) or query + prior_draft + critique (later rounds)
    draft       = Runner.run_sync(generator_agent, gen_prompt).final_output
    critique    = Runner.run_sync(critic_agent, draft_prompt).final_output  # Critique object
    if critique.score >= QUALITY_THRESHOLD: break
```
The `gen_prompt` grows richer each round, including the previous draft and all weakness/suggestion fields from the `Critique` object.

---

## Framework Comparison Summary

| Aspect | OpenAI SDK | OpenAI Agents SDK | LangChain | LangGraph |
|---|---|---|---|---|
| **Abstraction** | Low — manual loop | High — `Runner` auto-loop | Medium — prebuilt agent | Medium — explicit graph |
| **Tool format** | Dict schemas | `@function_tool` (type hints) | `@tool` decorator | `@tool` + `.bind_tools()` |
| **Structured output** | `response_format` JSON | `output_type=PydanticModel` | `.with_structured_output()` | `.with_structured_output()` |
| **Multi-agent** | Sequential function calls | `Agent` handoffs or orchestrated `Runner` calls | Chains / LCEL | Nodes + conditional edges |
| **Debugging** | Print statements | `result.new_items` trace | `verbose=True` | State inspection at each node |
| **LangSmith tracing** | Manual `@traceable` | Manual `@traceable` | Automatic | Automatic |
| **Best for** | Custom control, minimal deps | Clean multi-agent, structured output | Rapid prototyping | Complex stateful workflows |
