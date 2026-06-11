"""
=============================================================
Day 1 – Agent Architecture | Pattern: ReAct
Framework: LangChain + LangGraph prebuilt  (Gemini 2.5 Flash)
=============================================================

LangChain 1.3+ removed AgentExecutor in favour of LangGraph's
prebuilt create_react_agent, which wires the same ReAct loop
as a proper state graph under the hood.

This script still uses LangChain's tool and LLM interfaces
(@tool, ChatGoogleGenerativeAI) — only the execution engine
has moved to langgraph.prebuilt.

create_react_agent builds this graph automatically:
  START -> llm -> should_continue? -> tools -> llm (loop)
                                   -> END

Tools
-----
  search_web        - Tavily real-time web search
  send_notification - Pushover push notification
"""

import os
from datetime import date

from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from langgraph.prebuilt import create_react_agent

from tools import get_langchain_tools

load_dotenv()
# -- LangSmith tracing ---------------------------------------------------------
# LangGraph runs are traced automatically once env vars are set.
# Add to .env:  LANGCHAIN_TRACING_V2=true
#               LANGCHAIN_API_KEY=<your-langsmith-key>
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGCHAIN_PROJECT", "AgentDemos-Day1-ReAct")
if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
    print(f"  [LangSmith] Tracing enabled -> project: {os.environ['LANGCHAIN_PROJECT']}")

CURRENT_YEAR = date.today().year

# -- LLM -----------------------------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)

# -- Tools ---------------------------------------------------------------------
tools = get_langchain_tools()

# -- System prompt -------------------------------------------------------------
SYSTEM = (
    f"Today's date is {date.today().strftime('%B %d, %Y')}. "
    "You are a research assistant with live internet access via the search_web tool. "
    "Your training data ends in early 2024, so anything after that MUST be looked up. "
    "RULE: call search_web immediately for any question about news, recent releases, "
    "current state of a project, or anything that may have changed — do NOT answer "
    "from memory for such questions. Never claim you cannot access the internet; "
    "you have search_web available right now.\n\n"
    "Tools:\n"
    "  - search_web: live Tavily web search\n"
    "  - send_notification: send a Pushover push notification\n"
)

# -- Agent (LangGraph prebuilt ReAct) ------------------------------------------
agent = create_react_agent(llm, tools, prompt=SYSTEM)


# -- Helper: extract plain text from content -----------------------------------

def _extract_text(content) -> str:
    """Handle both plain string and list-of-blocks content (langchain-google-genai)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


# -- ReAct Agent ---------------------------------------------------------------

@traceable(name="ReAct-LangChain")
def react_agent(query: str) -> str:
    """Run the LangChain + LangGraph prebuilt ReAct agent."""
    print(f"\n{'='*64}")
    print(f"  ReAct Agent  |  LangChain + LangGraph prebuilt + Gemini 2.5 Flash")
    print(f"  Query: {query}")
    print(f"{'='*64}\n")

    result = agent.invoke({"messages": [HumanMessage(content=query)]})

    # Print the tool call steps from the message trace
    for msg in result["messages"]:
        role = type(msg).__name__.replace("Message", "")
        if role == "Tool":
            print(f"  <- TOOL RESULT: {_extract_text(msg.content)[:200]}")
        elif role == "AI" and hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"  -> ACTION: {tc['name']}({tc['args']})")

    answer = _extract_text(result["messages"][-1].content)
    print(f"\n[OK] FINAL ANSWER:\n  {answer}")
    return answer


# -- Entry point ---------------------------------------------------------------

if __name__ == "__main__":
    react_agent(
        f"What are the latest developments in LangChain agents in {CURRENT_YEAR}? "
        "Summarise in 3 bullet points, then send a push notification with the highlights."
    )
