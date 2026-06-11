# Week 7: Agentic Systems & Multi-Agent
### Hexaware AI Architecture Training

> *Building AI systems that act, not just respond — orchestration patterns, memory, tool design*

---

## Structure

```
AgentDemos/
├── .env                                  ← API keys (copy from below and fill in)
│
├── day1_agent_architecture/              ← ReAct | Plan-and-Execute | Reflexion
│   ├── tools.py                          ← Shared: Tavily search + Pushover notify
│   ├── 01_react_openai_sdk.py            ← ReAct — raw OpenAI SDK (manual loop)
│   ├── 02_react_langchain.py             ← ReAct — LangChain + LangGraph prebuilt
│   ├── 03_react_langgraph.py             ← ReAct — LangGraph state machine
│   ├── 04_react_openai_agents_sdk.py     ← ReAct — OpenAI Agents SDK (auto loop)
│   ├── 05_plan_execute_openai_sdk.py     ← Plan-and-Execute — OpenAI SDK
│   ├── 06_plan_execute_langchain.py      ← Plan-and-Execute — LangChain
│   ├── 07_plan_execute_langgraph.py      ← Plan-and-Execute — LangGraph
│   ├── 08_plan_execute_openai_agents_sdk.py  ← Plan-and-Execute — Agents SDK (3 agents)
│   ├── 09_reflexion_openai_sdk.py        ← Reflexion — OpenAI SDK
│   ├── 10_reflexion_langchain.py         ← Reflexion — LangChain
│   ├── 11_reflexion_langgraph.py         ← Reflexion — LangGraph
│   └── 12_reflexion_openai_agents_sdk.py ← Reflexion — Agents SDK (structured critique)
│
├── day2_memory_context/                  ← Short-term | Vector store | Episodic | Semantic | Persistence
│   ├── 01_short_term_memory.py           ← Sliding window + summarising buffer
│   ├── 02_long_term_vector_store.py      ← ChromaDB + Gemini embeddings
│   ├── 03_episodic_memory.py             ← Timestamped events + time-range retrieval
│   ├── 04_semantic_memory.py             ← Concept-based knowledge store
│   ├── 05_context_window_management.py   ← Token counting + strategy advisor
│   └── 06_langgraph_persistence.py       ← MemorySaver + SqliteSaver + time travel
│
├── day3_tool_mcp_design/                 ← Tool design | MCP | Versioning | Retry
│   ├── 01_tool_design_basics.py          ← Bad vs good patterns + live demo
│   ├── 02_mcp_server_pattern.py          ← MCP server with 3 tools
│   ├── 03_tool_versioning.py             ← v1→v2 migration + A/B testing
│   └── 04_failure_retry_design.py        ← Tenacity retry + circuit breaker + timeout
│
├── day4_multi_agent_systems/             ← Supervisor | Debate | Communication | Safety
│   ├── 01_supervisor_pattern.py          ← LangGraph supervisor + 3 workers
│   ├── 02_debate_critique_topology.py    ← Adversarial debate + peer review
│   ├── 03_agent_communication.py         ← Typed messages + blackboard pattern
│   └── 04_runaway_agent_prevention.py    ← Budget + loop detection + human-in-loop
│
└── day5_agent_build_lab/                 ← Capstone: full 3-agent pipeline
    ├── 01_three_agent_pipeline.py        ← Orchestrator → Validator → Quality Gate
    └── 02_pipeline_with_memory.py        ← Same pipeline + ChromaDB persistent memory
```

---

## Quick Start

```bash
# 1. Install dependencies for the day you're working on
pip install google-generativeai langchain-google-genai langgraph langsmith
pip install tavily-python python-dotenv requests
pip install openai openai-agents                     # Day 1 Agents SDK files
pip install chromadb                                 # Day 2 / Day 5 memory files

# 2. Set up your .env (see template below)
# Edit .env with your API keys

# 3. Run any script from its folder
cd day1_agent_architecture
python 01_react_openai_sdk.py
```

---

## .env Template

```
# Gemini (Google AI Studio — https://aistudio.google.com/app/apikey)
GOOGLE_API_KEY=your_google_api_key_here

# Tavily search (https://tavily.com — free tier available)
TAVILY_API_KEY=your_tavily_api_key_here

# Pushover push notifications (https://pushover.net/apps/build)
PUSHOVER_APP_TOKEN=your_pushover_app_token_here
PUSHOVER_USER_KEY=your_pushover_user_key_here

# LangSmith tracing (https://smith.langchain.com — free tier available)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=AgentDemos-Week7
```

---

## API Keys

| Key | Where to get | Required for |
|---|---|---|
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/app/apikey) | All scripts |
| `TAVILY_API_KEY` | [Tavily](https://tavily.com) — free tier | All search tools |
| `PUSHOVER_APP_TOKEN` + `PUSHOVER_USER_KEY` | [Pushover](https://pushover.net) — $5 one-time | Notification tools |
| `LANGCHAIN_API_KEY` | [LangSmith](https://smith.langchain.com) — free tier | LangGraph tracing |

---

## LLM: Gemini 2.5 Flash

All scripts use **Gemini 2.5 Flash** via:

| Framework | How |
|---|---|
| OpenAI SDK | `OpenAI(base_url="...googleapis.com/v1beta/openai/")` |
| OpenAI Agents SDK | `set_default_openai_client(AsyncOpenAI(base_url=...))` + `set_default_openai_api("chat_completions")` |
| LangChain / LangGraph | `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` |

---

## LangSmith Tracing

All LangGraph and OpenAI Agents SDK scripts automatically emit traces to LangSmith when
`LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are set in `.env`.

Each script:
- Sets a day-specific **project name** (e.g., `AgentDemos-Day1-ReAct`) so traces are grouped in the UI
- Wraps the main entry-point function with `@traceable(name="...")` for a named parent span
- Prints `[LangSmith] Tracing enabled -> project: ...` on startup so you know tracing is active

View traces at **[smith.langchain.com](https://smith.langchain.com)**.

---

## Framework Comparison (Day 1)

| Aspect | OpenAI SDK | OpenAI Agents SDK | LangChain | LangGraph |
|---|---|---|---|---|
| **Abstraction** | Low — manual loop | High — auto loop | Medium — prebuilt agent | Medium — explicit graph |
| **Tool format** | Dict schemas | `@function_tool` | `@tool` decorated | `@tool` + `.bind_tools()` |
| **Structured output** | `response_format` JSON | `output_type=PydanticModel` | `.with_structured_output()` | `.with_structured_output()` |
| **Multi-agent** | Manual orchestration | `Agent` handoffs | Chains | Nodes + conditional edges |
| **Debugging** | Print statements | `result.new_items` trace | `verbose=True` | State inspection per node |
| **Best for** | Custom control, minimal deps | Clean multi-agent pipelines | Rapid prototyping | Complex stateful workflows |

---

## Week Deliverable

**Agent Design Blueprint** — Build a 2-3 agent pipeline from Day 5:
1. Choose a real business use case
2. Define: agent roles, tools, memory type, communication protocol
3. Implement using the Day 5 pipeline as your template
4. Add guardrails from Day 4

---

## Key Topics

`ReAct pattern` · `Plan-and-Execute` · `Reflexion` · `Agent memory` · `MCP server design` · `Tool design` · `Multi-agent orchestration` · `Agent safety` · `LangSmith tracing`
