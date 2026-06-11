# Day 5 – Agent Build Lab

> **Week 7: Agentic Systems & Multi-Agent** | Hexaware Training Program

## Topic Overview

End-to-end build of a 3-agent pipeline combining all week's concepts:
Orchestrator → Domain Validator → Quality Gate.

---

## Scripts

| File | Topic |
|---|---|
| `01_three_agent_pipeline.py` | Full pipeline: Orchestrator → Domain Validator → Quality Gate |
| `02_pipeline_with_memory.py` | Same pipeline with persistent vector memory |

---

## Setup

```bash
pip install -r requirements.txt
# Ensure ../.env has GOOGLE_API_KEY, TAVILY_API_KEY, PUSHOVER_*, LANGCHAIN_API_KEY
python 01_three_agent_pipeline.py
```

---

## Pipeline Architecture

```
User Request
     │
     ▼
┌────────────┐
│Orchestrator│  Plans subtasks, delegates to specialist agents
└─────┬──────┘
      │ task assignment
      ▼
┌─────────────────┐
│ Domain Validator│  Verifies claims, checks facts, flags issues
└────────┬────────┘
         │ validated draft
         ▼
┌──────────────┐
│ Quality Gate │  Final review: completeness, format, safety
└──────────────┘
         │
         ├── PASS → deliver to user
         └── FAIL → route back to Orchestrator with issues
```

## Week 7 Concepts Applied

| Concept | Where Applied |
|---|---|
| ReAct pattern | Orchestrator's tool use loop |
| Plan-and-Execute | Orchestrator creates plan; Domain Validator executes checks |
| Reflexion | Quality Gate feedback → Orchestrator revision |
| Short-term memory | Conversation context across agents |
| Long-term memory | Vector store for domain knowledge |
| Tool design | Structured tool schemas with error handling |
| Multi-agent comms | Typed messages between pipeline stages |
| Safety guardrails | Token budget + output validation at Quality Gate |
