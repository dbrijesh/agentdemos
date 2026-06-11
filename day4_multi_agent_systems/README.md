# Day 4 – Multi-Agent Systems

> **Week 7: Agentic Systems & Multi-Agent** | Hexaware Training Program

## Topic Overview

Single agents have limits: context windows, specialisation, and parallelism.
Multi-agent systems overcome these by coordinating multiple specialised agents.

---

## Scripts

| File | Topic |
|---|---|
| `01_supervisor_pattern.py` | Supervisor routes tasks to specialised worker agents |
| `02_debate_critique_topology.py` | Agents debate a topic; third agent synthesises |
| `03_agent_communication.py` | Structured message passing between agents |
| `04_runaway_agent_prevention.py` | Safety guardrails: budgets, timeouts, validators |

---

## Setup

```bash
pip install -r requirements.txt
# Ensure ../.env has GOOGLE_API_KEY, TAVILY_API_KEY, PUSHOVER_*, LANGCHAIN_API_KEY
python 01_supervisor_pattern.py
```

---

## Key Concepts

### Supervisor Pattern

```
         ┌─────────────┐
   Input │  Supervisor  │  Decides which agent handles each sub-task
         └──────┬───────┘
                │
        ┌───────┼───────┐
        ▼       ▼       ▼
   [Worker A][Worker B][Worker C]
   (Research)(Coder)  (Writer)
        │       │       │
        └───────┴───────┘
                │
         ┌──────▼───────┐
         │  Supervisor  │  Aggregates results
         └──────────────┘
```

### Debate & Critique Topology

```
Question
   │
   ├──→ [Agent A: argue FOR]   → position_a
   ├──→ [Agent B: argue AGAINST] → position_b
   │
   └──→ [Moderator: synthesise] → balanced conclusion
```

### Runaway Agent Prevention

| Risk | Mitigation |
|---|---|
| Infinite tool loops | `max_iterations` hard cap |
| Cost overrun | Token budget counter + circuit breaker |
| Harmful actions | Output validator before side-effectful tools |
| Stuck planning | Timeout watchdog |
| Prompt injection | Input sanitisation + role separation |
