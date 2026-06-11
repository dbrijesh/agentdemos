"""
=============================================================
Day 4 – Multi-Agent Systems | Topic: Debate & Critique Topology
Framework: CrewAI + Gemini 2.0 Flash
=============================================================

Debate & Critique topology uses multiple agents with opposing or
complementary viewpoints to produce a more balanced, rigorous output.

Topologies shown
----------------
  1. Adversarial Debate:
     Proponent argues FOR -> Opponent argues AGAINST -> Moderator synthesises

  2. Peer Review (Critique):
     Author writes -> Reviewer critiques -> Author revises -> Editor finalises

  3. Panel Discussion:
     3 domain experts each weigh in -> Moderator synthesises consensus

Use cases
---------
  • Decision analysis ("Should we use microservices?")
  • Risk assessment ("What could go wrong?")
  • Research validation (multiple perspectives on findings)
  • Content quality (peer-review loop)
"""

import os

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

gemini = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.4,
)

# -- Optional search tool ------------------------------------------------------
from tavily import TavilyClient as _TavilyClient

class SearchInput(BaseModel):
    query: str = Field(description="Search query")

class SearchTool(BaseTool):
    name: str = "search_web"
    description: str = "Search for supporting evidence."
    args_schema: type[BaseModel] = SearchInput
    def _run(self, query: str) -> str:
        try:
            c = _TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
            r = c.search(query, max_results=3)
            return "\n".join(f"• {x['title']}: {x['content'][:200]}"
                             for x in r.get("results", []))
        except Exception as e:
            return f"Search error: {e}"


# ===============================================================================
# Topology 1: Adversarial Debate
# ===============================================================================

def run_adversarial_debate(question: str) -> str:
    """Two agents debate a question; a moderator produces a balanced conclusion."""
    print(f"\n{'-'*60}")
    print(f"  DEBATE: {question}")
    print(f"{'-'*60}\n")

    proponent = Agent(
        role="Devil's Advocate (FOR)",
        goal=f"Make the strongest possible case IN FAVOUR of: {question}",
        backstory="You are a skilled debater who always argues for the affirmative position.",
        llm=gemini, verbose=True, allow_delegation=False,
        tools=[SearchTool()],
    )

    opponent = Agent(
        role="Sceptic (AGAINST)",
        goal=f"Make the strongest possible case AGAINST: {question}",
        backstory="You are a rigorous sceptic who always challenges conventional wisdom.",
        llm=gemini, verbose=True, allow_delegation=False,
        tools=[SearchTool()],
    )

    moderator = Agent(
        role="Impartial Moderator",
        goal="Synthesise both sides into a balanced, nuanced conclusion.",
        backstory="You are an objective moderator who identifies merit in both arguments.",
        llm=gemini, verbose=True, allow_delegation=False,
    )

    task_for = Task(
        description=f"Argue FOR: {question}\nBuild 3 strong supporting arguments with evidence.",
        expected_output="3 well-argued points supporting the affirmative position.",
        agent=proponent,
    )
    task_against = Task(
        description=f"Argue AGAINST: {question}\nBuild 3 strong counterarguments with evidence.",
        expected_output="3 well-argued points opposing the affirmative position.",
        agent=opponent,
    )
    task_moderate = Task(
        description=(
            "Review both arguments above. Identify the strongest points from each side. "
            "Produce a balanced verdict: where each side is right, and your overall conclusion."
        ),
        expected_output="A balanced analysis with a clear, nuanced conclusion.",
        agent=moderator,
        context=[task_for, task_against],
    )

    crew   = Crew(agents=[proponent, opponent, moderator],
                  tasks=[task_for, task_against, task_moderate],
                  process=Process.sequential, verbose=True)
    result = crew.kickoff()
    return str(result)


# ===============================================================================
# Topology 2: Peer Review
# ===============================================================================

def run_peer_review(topic: str) -> str:
    """Author writes -> Reviewer critiques -> Author revises -> Editor finalises."""
    print(f"\n{'-'*60}")
    print(f"  PEER REVIEW: {topic}")
    print(f"{'-'*60}\n")

    author = Agent(
        role="Technical Author",
        goal="Write accurate, clear technical content.",
        backstory="You write technical documentation and blog posts.",
        llm=gemini, verbose=True, allow_delegation=False,
        tools=[SearchTool()],
    )
    reviewer = Agent(
        role="Peer Reviewer",
        goal="Identify technical inaccuracies, unclear explanations, and missing context.",
        backstory="You are a senior engineer who gives tough but fair code and content reviews.",
        llm=gemini, verbose=True, allow_delegation=False,
    )
    editor = Agent(
        role="Final Editor",
        goal="Polish the revised content into its best possible form.",
        backstory="You are a technical editor focused on clarity and impact.",
        llm=gemini, verbose=True, allow_delegation=False,
    )

    write_task = Task(
        description=f"Write a 300-word technical explanation of: {topic}",
        expected_output="A clear technical explanation suitable for intermediate developers.",
        agent=author,
    )
    review_task = Task(
        description=(
            "Review the content above for: accuracy, clarity, completeness, and structure. "
            "List specific issues and improvements needed."
        ),
        expected_output="A bullet-point review with specific, actionable feedback.",
        agent=reviewer, context=[write_task],
    )
    revise_task = Task(
        description="Rewrite the original content incorporating all reviewer feedback.",
        expected_output="An improved version addressing all review points.",
        agent=author, context=[write_task, review_task],
    )
    edit_task = Task(
        description="Polish the revised content: fix any remaining issues, improve flow.",
        expected_output="The final, publication-ready version of the content.",
        agent=editor, context=[revise_task],
    )

    crew   = Crew(agents=[author, reviewer, editor],
                  tasks=[write_task, review_task, revise_task, edit_task],
                  process=Process.sequential, verbose=True)
    result = crew.kickoff()
    return str(result)


# --- Demo ---------------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "="*64)
    print("  Day 4 – Debate & Critique Topology Demo")
    print("="*64)

    # Debate
    debate_result = run_adversarial_debate(
        "Should AI agents be given direct access to production databases without human approval?"
    )
    print(f"\n[OK] DEBATE VERDICT:\n{debate_result[:500]}")

    # Peer review
    review_result = run_peer_review(
        "The Supervisor pattern in multi-agent LLM systems"
    )
    print(f"\n[OK] PEER REVIEWED CONTENT:\n{review_result[:500]}")
