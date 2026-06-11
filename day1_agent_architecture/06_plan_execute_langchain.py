"""
=============================================================
Day 1 – Agent Architecture | Pattern: Plan-and-Execute
Framework: LangChain  (Gemini 2.0 Flash via langchain-google-genai)
=============================================================

LangChain Implementation
------------------------
  Planner  : ChatGoogleGenerativeAI + structured output (list of steps)
  Executor : create_tool_calling_agent inside an AgentExecutor
  Synthesizer : plain LLM call to merge step outputs

LangChain-specific techniques shown
-------------------------------------
  • with_structured_output() for typed plan extraction
  • StrOutputParser for clean string responses
  • RunnableLambda for lightweight LCEL steps
  • ChatPromptTemplate for reusable prompt templates

Tools
-----
  search_web        – Tavily real-time web search
  send_notification – Pushover push notification
"""

import os
from datetime import date

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from tools import get_langchain_tools

load_dotenv()
CURRENT_YEAR = date.today().year

# -- LLM -----------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)

lc_tools = get_langchain_tools()


# -- Structured output schema for the planner ----------------------------------

class Plan(BaseModel):
    steps: list[str] = Field(description="Ordered list of concrete steps to execute")


# --- Phase 1: Planner chain ---------------------------------------------------

planner_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a task planner. Break the user's request into an ordered list of "
        "concrete, specific steps that an executor agent can carry out one by one.",
    ),
    ("human", "{query}"),
])

# with_structured_output uses function calling under the hood to return a Plan object
planner_chain = planner_prompt | llm.with_structured_output(Plan)


# --- Phase 2: Executor agent --------------------------------------------------

executor_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a capable executor. Carry out the given step using tools when needed.\n"
        "Previous context:\n{context}",
    ),
    ("human",      "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

exec_agent   = create_tool_calling_agent(llm, lc_tools, executor_prompt)
exec_executor = AgentExecutor(
    agent=exec_agent,
    tools=lc_tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True,
)


# --- Phase 3: Synthesizer chain -----------------------------------------------

synth_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a synthesiser. Combine the execution results into a clear final answer.",
    ),
    ("human", "Original request: {query}\n\nExecution log:\n{log}"),
])

synthesizer_chain = synth_prompt | llm | StrOutputParser()


# --- Plan-and-Execute Agent ---------------------------------------------------

def plan_execute_agent(query: str) -> str:
    """Full Plan-and-Execute pipeline using LangChain."""
    print(f"\n{'='*64}")
    print(f"  Plan-and-Execute  |  LangChain + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    # -- Plan ----------------------------------------------------------
    print("\n[PLANNING]")
    plan: Plan = planner_chain.invoke({"query": query})
    for i, step in enumerate(plan.steps, 1):
        print(f"  {i}. {step}")

    # -- Execute --------------------------------------------------------
    results: list[str] = []
    context_parts: list[str] = []

    for i, step in enumerate(plan.steps, 1):
        print(f"\n[EXECUTE Step {i}/{len(plan.steps)}] {step}")
        context = "\n".join(context_parts) or "None yet."

        resp = exec_executor.invoke({"input": step, "context": context})
        result = resp.get("output", "(no output)")
        results.append(result)
        context_parts.append(f"Step {i} ({step}): {result}")
        print(f"  -> {result[:200]}")

    # -- Synthesize -----------------------------------------------------
    print("\n[SYNTHESIZING]")
    log = "\n\n".join(
        f"Step {i+1}: {s}\nResult: {r}" for i, (s, r) in enumerate(zip(plan.steps, results))
    )
    answer = synthesizer_chain.invoke({"query": query, "log": log})
    print(f"\n[OK] FINAL ANSWER:\n{answer}")
    return answer


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    plan_execute_agent(
        f"Research vector databases suitable for production AI agents in {CURRENT_YEAR} — "
        "focus on Pinecone, Weaviate, and Chroma. Compare on cost, scalability, "
        "and ease of use. Send a push notification with your top recommendation."
    )
