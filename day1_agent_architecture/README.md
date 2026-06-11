# Day 1 – Agent Architecture

> **Week 7: Agentic Systems & Multi-Agent** | Hexaware Training Program

## Topic Overview

Building AI systems that *act*, not just respond. Day 1 covers the three foundational agent reasoning patterns and the Orchestrator-Executor-Validator triad.

---

## Patterns Covered

| Pattern | Core Idea | When to Use |
|---|---|---|
| **ReAct** | Interleave Thought → Action → Observation | Open-ended tasks needing tool use and dynamic reasoning |
| **Plan-and-Execute** | Generate a full plan first, then execute step-by-step | Tasks with predictable sub-steps; better latency control |
| **Reflexion** | Generate → Critique → Revise iteratively | Tasks needing quality improvement; self-correcting agents |

---

## Framework Samples

Each pattern is implemented in **4 frameworks**:

| File | Framework | Pattern |
|---|---|---|
| `01_react_openai_sdk.py` | OpenAI SDK (Gemini compat.) | ReAct |
| `02_react_langchain.py` | LangChain | ReAct |
| `03_react_langgraph.py` | LangGraph | ReAct |
| `04_react_crewai.py` | CrewAI | ReAct |
| `05_plan_execute_openai_sdk.py` | OpenAI SDK | Plan-and-Execute |
| `06_plan_execute_langchain.py` | LangChain | Plan-and-Execute |
| `07_plan_execute_langgraph.py` | LangGraph | Plan-and-Execute |
| `08_plan_execute_crewai.py` | CrewAI | Plan-and-Execute |
| `09_reflexion_openai_sdk.py` | OpenAI SDK | Reflexion |
| `10_reflexion_langchain.py` | LangChain | Reflexion |
| `11_reflexion_langgraph.py` | LangGraph | Reflexion |
| `12_reflexion_crewai.py` | CrewAI | Reflexion |

---

## Tools Available

- **Tavily** (`search_web`) – Real-time web search
- **Pushover** (`send_notification`) – Push notifications to your device

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy and fill in env vars
cp ../.env.example .env
# Edit .env with your API keys

# 3. Run any script
python 01_react_openai_sdk.py
```

### API Keys needed
- `GOOGLE_API_KEY` – [Google AI Studio](https://aistudio.google.com/app/apikey)
- `TAVILY_API_KEY` – [Tavily](https://tavily.com)
- `PUSHOVER_APP_TOKEN` + `PUSHOVER_USER_KEY` – [Pushover](https://pushover.net)

---

## Pattern Deep-Dives

### ReAct (Reasoning + Acting)
```
User Query
    │
    ▼
[LLM: Thought] ──────────────────────→ Final Answer
    │
  tool_call
    │
    ▼
[Tool Executes]
    │
  Observation
    │
    └──→ [LLM: Thought again]
```

The agent loops until it produces a response with no tool calls. Pioneered in the paper *"ReAct: Synergizing Reasoning and Acting in Language Models"* (Yao et al., 2022).

### Plan-and-Execute
```
User Query
    │
    ▼
[Planner LLM] → [Step 1, Step 2, ..., Step N]
                        │
                        ▼
                [Executor: Run Step 1] → result_1
                [Executor: Run Step 2] → result_2
                        ...
                        │
                        ▼
               [Synthesizer LLM] → Final Answer
```

Separates planning from execution. The planner thinks globally; the executor thinks locally. More predictable and debuggable than ReAct.

### Reflexion
```
User Query
    │
    ▼
[Initial Draft] ──────────────────────────────→ (if good enough) Final Answer
    │
[Critic LLM: What's wrong?]
    │
  Critique
    │
    ▼
[Reviser LLM: Improve based on critique]
    │
  Revised Draft
    │
    └──→ [Critic again] (up to N rounds)
```

Self-improvement loop. The agent critiques its own output and revises it. Based on *"Reflexion: Language Agents with Verbal Reinforcement Learning"* (Shinn et al., 2023).

---

## Orchestrator-Executor-Validator Triad

A production-ready architectural pattern combining all three roles:

```
         ┌─────────────┐
    ─────│ Orchestrator│─────  Decides WHAT to do and WHO does it
         └──────┬──────┘
                │ delegates tasks
         ┌──────▼──────┐
         │  Executor   │       Actually DOES the work (tools, APIs, code)
         └──────┬──────┘
                │ output
         ┌──────▼──────┐
         │  Validator  │       Checks if output meets quality criteria
         └─────────────┘
                │ pass/fail
                └──→ back to Orchestrator if fail
```

See `08_plan_execute_crewai.py` for a full triad implementation.
