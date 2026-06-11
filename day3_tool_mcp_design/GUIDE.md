# Day 3 – Tool & MCP Design: Code Guide

Complete reference for every import, function, and class across all Day 3 scripts.

---

## `01_tool_design_basics.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `functools` | stdlib | `wraps` for preserving function metadata in decorators |
| `time` | stdlib | Timing tool latency |
| `requests` | `requests` | HTTP calls (weather API) |
| `AgentExecutor, create_tool_calling_agent` | `langchain.agents` | LangChain agent + loop runner |
| `ChatPromptTemplate` | `langchain_core.prompts` | Prompt with `agent_scratchpad` placeholder |
| `tool` | `langchain_core.tools` | `@tool` decorator for LangChain tool registration |
| `ChatGoogleGenerativeAI` | `langchain_google_genai` | Gemini LLM wrapper |

### Functions

#### `_safe_request(url, params, timeout) → dict | str`
Shared HTTP GET helper. Catches `Timeout`, `ConnectionError`, `HTTPError`, and all other exceptions, returning them as descriptive strings rather than raising. This is the pattern all tools should follow: **never raise, always return a string**.

#### `search_recent_news(query, days_back=7, max_results=5) → str`
`@tool` decorated. Calls Tavily client. The function name uses a verb-noun convention (`search_recent_news` not `news`) and the docstring explains both WHAT it does and WHEN to use it. Returns formatted `[N] Title\nContent` snippets.

#### `get_current_weather(city, units="celsius") → str`
`@tool` decorated. Two-step process:
1. Geocoding: `geocoding-api.open-meteo.com` → get lat/lon from city name
2. Weather: `api.open-meteo.com/v1/forecast` → get current conditions
Uses `_safe_request()` for both calls. Returns a human-readable formatted string.

#### `calculate_expression(expression) → str`
`@tool` decorated. Uses `eval()` with a restricted `safe_globals` dict that only exposes math functions. **Never exposes `__builtins__`** — this prevents code injection. Returns `"expression = result"` format.

---

## `02_mcp_server_pattern.py`

### Imports (when `mcp` is installed)
| Import | From | Purpose |
|---|---|---|
| `Server` | `mcp.server` | MCP server instance |
| `stdio_server` | `mcp.server.stdio` | Transport: communicate over stdin/stdout |
| `types` as `mcp_types` | `mcp` | `Tool`, `TextContent`, and other MCP schema types |
| `StructuredTool` | `langchain_core.tools` | LangChain tool built from a function + Pydantic schema |

### MCP Server Decorators

#### `@mcp_server.list_tools()` on `list_tools() → list[mcp_types.Tool]`
This async function is called by MCP clients at startup to discover what tools the server exposes. Each `mcp_types.Tool` has `name`, `description`, and `inputSchema` (a JSON Schema dict).

#### `@mcp_server.call_tool()` on `call_tool(name, arguments) → list[mcp_types.TextContent]`
Dispatcher. Routes to the correct implementation based on `name`. Always returns a list of `TextContent` objects. Returns `[TextContent(type="text", text="...")]` — the `type` field must be `"text"`.

### Key Concept: MCP Transport
```python
asyncio.run(stdio_server(mcp_server))
```
`stdio_server` wraps the server in a JSON-RPC 2.0 communication layer over stdin/stdout. This is the most common transport for local tool servers (the LLM client spawns the server as a subprocess).

### Functions

#### `_mcp_search_web(query, max_results=3) → str`
The actual implementation behind the `search_web` MCP tool. Used both by the MCP server's `call_tool` handler and directly by the LangChain `mcp_search_tool`.

### Client-Side Pattern: `mcp_search_tool`
```python
mcp_search_tool = StructuredTool.from_function(
    func=_mcp_search_web, name="search_web", args_schema=SearchInput
)
```
`StructuredTool.from_function` creates a LangChain-compatible tool from a plain function + Pydantic input schema. This simulates what an MCP *client* does: it receives the tool schema from the server and creates a local callable.

---

## `03_tool_versioning.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `dataclass, field` | `dataclasses` | `ToolVersion` metadata container |
| `StructuredTool` | `langchain_core.tools` | LangChain tool from function + schema |
| `BaseModel, Field` | `pydantic` | Input schemas for each tool version |

### Classes

#### `ToolVersion` (dataclass)
Metadata container: `name`, `version` (semver string), `description`, `deprecated: bool`, `successor: str`, `deprecated_on: str`, `call_count: int`.
- `record_call()` — increments `call_count`. Useful for usage analytics.

#### `ToolRegistry`
- `_registry: dict[str, dict[str, ToolVersion]]` — nested: `tool_name → version_string → ToolVersion`
- `register(meta, fn) → fn` — adds to registry, returns the original function
- `get_latest(name) → str | None` — returns the highest non-deprecated version using `max()` with a list comprehension key on version number parts
- `report()` — prints all registered tools with status and call counts

### Functions

#### `_search_v1(query) → str`
Returns `str(results.get("results", []))` — raw Python list representation. Demonstrates a **bad** return format: the LLM receives `[{'title': ..., 'content': ...}]` which is hard to parse.

#### `_search_v2(query, max_results=3, search_type="general") → str`
Returns formatted `[N] Title\nURL\nContent` string. Demonstrates a **good** return format.

#### `ab_test_tools(query, tool_a, tool_b, ...) → dict`
Runs both tools on the same query, measures wall-clock latency with `time.perf_counter()`, and returns a comparison dict with `output`, `latency`, and `length` for each version.

---

## `04_failure_retry_design.py`

### Imports
| Import | From | Purpose |
|---|---|---|
| `functools` | stdlib | `wraps` for decorator metadata preservation |
| `time` | stdlib | Timing and circuit breaker open/close timestamps |
| `Event, Thread` | `threading` | Timeout implementation (Windows-compatible) |
| `retry, retry_if_exception_type` | `tenacity` | Retry decorator builder |
| `stop_after_attempt` | `tenacity` | Stop retrying after N attempts |
| `wait_exponential` | `tenacity` | Exponential backoff between retries |
| `before_sleep_log` | `tenacity` | Log a message before each retry sleep |

### Decorators / Higher-Order Functions

#### `safe_tool(fn) → fn`
Wraps any function to catch all exceptions and return them as descriptive error strings. Applied as `@safe_tool` before `@tool` so errors reach the LLM as readable observations, not crashes.

#### `with_timeout(seconds) → decorator`
Returns a decorator that runs the function in a daemon thread. Uses `threading.Event` to wait up to `seconds`. If the event is not set within the timeout, returns an error string. **Thread-based rather than signal-based** because signals only work on the main thread and `SIGALRM` is not available on Windows.

### Classes

#### `CircuitBreaker(max_failures=3, reset_timeout=60)`
- `failures: int` — consecutive failure counter
- `open_until: float` — epoch timestamp; circuit is "open" (blocked) until this time
- `__call__(fn) → fn` — makes the class callable as a decorator
- When `failures >= max_failures`: returns an error string immediately without calling `fn`, sets `open_until = now + reset_timeout`
- On success: resets `failures = 0`

### Custom Exceptions
- `RateLimitError` — raised on HTTP 429
- `ServiceUnavailableError` — raised on HTTP 502/503/504

### Functions

#### `_classify_http_error(status_code) → Exception | None`
Maps HTTP status codes to exception types. Returns `None` for non-error codes. Separates *transient* errors (retryable) from others.

#### `_fetch_with_retry(url, params) → dict`
Uses `@retry()` from `tenacity` with:
- `retry=retry_if_exception_type(...)` — only retry on transient errors
- `wait=wait_exponential(multiplier=1, min=1, max=30)` — 1s, 2s, 4s, 8s... up to 30s
- `stop=stop_after_attempt(4)` — give up after 4 total attempts
- `reraise=True` — after exhausting retries, re-raise the last exception

#### `search_with_fallback(query) → str`
Tries Tavily first. On any exception, falls back to the DuckDuckGo Instant Answer API (free, no key). If both fail, returns a graceful "unavailable" message. Pattern: **primary → fallback → stub**.

---

## Tool Design Principles Summary

| Principle | Pattern | Example |
|---|---|---|
| Verb-noun naming | `search_recent_news` | Not `news` or `get_info` |
| Rich docstring | Explain what AND when | "Use this when the user asks about X" |
| Typed params | Pydantic / annotated | `query: str, max_results: int = 5` |
| Never raise | `safe_tool` decorator | Returns `"Error: ..."` string |
| Retry transient | `tenacity` + `@retry` | 429, 503, timeout |
| Circuit breaker | `CircuitBreaker` class | Stop after 3 consecutive failures |
| Fallback chain | Primary → fallback → stub | Tavily → DuckDuckGo → error |
| Timeout | `with_timeout(N)` | Kill after 15s |
| Versioning | `ToolRegistry` | v1 → v2 with A/B testing |
| MCP | `Server` + `@list_tools` | Discoverable via JSON-RPC |
