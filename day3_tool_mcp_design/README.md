# Day 3 – Tool & MCP Design

> **Week 7: Agentic Systems & Multi-Agent** | Hexaware Training Program

## Topic Overview

Poorly designed tools are the #1 source of agent failures. Day 3 covers
how to design tools that agents call correctly, reliably, and safely.

---

## Scripts

| File | Topic |
|---|---|
| `01_tool_design_basics.py` | Well-designed vs poorly-designed tool patterns |
| `02_mcp_server_pattern.py` | Model Context Protocol server implementation |
| `03_tool_versioning.py` | Tool versioning and backwards-compatibility |
| `04_failure_retry_design.py` | Retry logic, timeouts, and fallback patterns |

---

## Setup

```bash
pip install -r requirements.txt
cp ../.env.example .env
python 01_tool_design_basics.py
```

---

## Key Concepts

### What Makes a Good Tool?

| Principle | Bad | Good |
|---|---|---|
| **Name** | `do_thing()` | `search_news(query, days_back)` |
| **Description** | "Does stuff" | "Search recent news articles published in the last N days" |
| **Parameters** | `data: dict` | `query: str, max_results: int = 5` |
| **Return** | Raw JSON blob | Formatted string the LLM can read |
| **Errors** | Raises exception | Returns error string: `"Error: rate limit exceeded"` |
| **Side effects** | Silent writes | Logged, reversible, or confirmed |

### MCP (Model Context Protocol)

MCP is Anthropic's open protocol for connecting LLMs to external tools and data sources.

```
  LLM Client
      │
      │  JSON-RPC over stdio / HTTP
      │
  MCP Server
      │
  ┌───┴────┐
  │ Tools  │   ← functions the LLM can call
  │Resources│  ← data the LLM can read
  │Prompts │   ← prompt templates
  └────────┘
```

### Failure & Retry Design

```
Tool call fails
      │
      ├── Transient? (timeout, 429, 503)
      │       └── Retry with exponential backoff
      │
      ├── Permanent? (404, 400, auth error)
      │       └── Return informative error string to LLM
      │
      └── Unknown?
              └── Log + return error string; don't raise
```
