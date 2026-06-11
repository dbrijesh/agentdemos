"""
=============================================================
Day 1 – Agent Architecture | Pattern: Reflexion
Framework: LangChain  (Gemini 2.0 Flash via langchain-google-genai)
=============================================================

LangChain LCEL (LangChain Expression Language) implementation.

Chains used
-----------
  generator_chain  : prompt | llm_with_tools | executor | StrOutputParser
  critic_chain     : prompt | llm_structured  (returns Critique pydantic model)
  revisor_chain    : prompt | llm_with_tools | executor | StrOutputParser

The reflexion loop calls these chains in sequence, passing
draft + feedback between them until the quality threshold is met.

LangChain techniques shown
---------------------------
  • with_structured_output(Critique) for typed critic output
  • RunnableWithFallbacks for graceful error handling
  • Streaming output from the generator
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

# -- LLM + tools ---------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3,
)

lc_tools = get_langchain_tools()

QUALITY_THRESHOLD = 8
MAX_ROUNDS        = 4


# -- Critic schema -------------------------------------------------------------

class Critique(BaseModel):
    score:    int = Field(description="Quality score 0-10 (10=perfect)")
    feedback: str = Field(description="Specific improvements needed; empty if score==10")


# --- Generator (LangChain AgentExecutor) --------------------------------------

def _make_agent_executor(system_msg: str) -> AgentExecutor:
    prompt = ChatPromptTemplate.from_messages([
        ("system",      system_msg),
        ("human",       "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    agent = create_tool_calling_agent(llm, lc_tools, prompt)
    return AgentExecutor(agent=agent, tools=lc_tools, verbose=False,
                         max_iterations=5, handle_parsing_errors=True)


generator_executor = _make_agent_executor(
    "You are a thorough writer. Research using tools if needed, then write a complete answer."
)

revisor_executor = _make_agent_executor(
    "You are a skilled editor. Use tools to fill gaps, then rewrite the draft incorporating all feedback."
)


# --- Critic chain -------------------------------------------------------------

critic_prompt = ChatPromptTemplate.from_messages([
    ("system",  "You are a strict quality critic. Evaluate the draft against the query."),
    ("human",
     "Query: {query}\n\nDraft:\n{draft}\n\nReturn a score (0-10) and specific feedback."),
])
critic_chain = critic_prompt | llm.with_structured_output(Critique)


# --- Reflexion Agent ----------------------------------------------------------

def reflexion_agent(query: str) -> str:
    print(f"\n{'='*64}")
    print(f"  Reflexion Agent  |  LangChain + Gemini 2.0 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}")

    # -- Initial generation ---------------------------------------------
    print("\n[Round 0] GENERATING...")
    result = generator_executor.invoke({"input": query})
    draft  = result.get("output", "")
    print(f"  Draft: {draft[:300]}")

    score = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        # -- Critique ----------------------------------------------------
        print(f"\n[Round {rnd}] CRITIQUING...")
        crit: Critique = critic_chain.invoke({"query": query, "draft": draft})
        score    = crit.score
        feedback = crit.feedback
        print(f"  Score: {score}/10  |  Feedback: {feedback[:200]}")

        if score >= QUALITY_THRESHOLD:
            print(f"  [OK] Quality threshold reached.")
            break

        # -- Revise ------------------------------------------------------
        print(f"\n[Round {rnd}] REVISING...")
        revise_input = (
            f"Original query: {query}\n\nCurrent draft:\n{draft}\n\n"
            f"Critic feedback:\n{feedback}\n\nWrite an improved version."
        )
        result = revisor_executor.invoke({"input": revise_input})
        draft  = result.get("output", draft)
        print(f"  Revised: {draft[:300]}")

    print(f"\n[OK] FINAL ANSWER (score {score}/10):\n{draft}")
    return draft


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    reflexion_agent(
        "Write a 250-word blog introduction explaining why ReAct, Plan-and-Execute, "
        "and Reflexion are the three foundational agent patterns every AI engineer "
        f"should know in {CURRENT_YEAR}."
    )
