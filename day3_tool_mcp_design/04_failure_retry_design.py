"""
=============================================================
Day 3 – Tool & MCP Design | Topic: Failure & Retry Design
Framework: LangChain + Tenacity + Gemini 2.0 Flash
=============================================================

Production agents fail silently because tools raise exceptions.
The LLM then hallucinates "the tool worked" or gets stuck in a loop.

This file shows patterns for building resilient tools:

  1. Never-raise wrapper        – Tools always return strings
  2. Exponential backoff        – Retry transient errors (429, 503, timeout)
  3. Fallback chain             – Try primary tool -> fallback -> stub
  4. Circuit breaker            – Stop calling a failing tool after N errors
  5. Timeout decorator          – Kill long-running tools
  6. Structured error response  – LLM-readable error with suggested action

Error taxonomy
--------------
  Transient  – Retry:   429 rate limit, 503 unavailable, timeout, connection error
  Permanent  – Report:  400 bad request, 401 unauthorised, 404 not found
  Unknown    – Log+Report: anything else
"""

import functools
import os
import time
from threading import Event, Thread
from typing import Any, Callable

import requests
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0,
)


# --- 1. Never-raise wrapper ---------------------------------------------------

def safe_tool(fn: Callable) -> Callable:
    """Decorator: catch all exceptions and return an error string."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> str:
        try:
            result = fn(*args, **kwargs)
            return str(result) if result is not None else "(tool returned nothing)"
        except Exception as e:
            error_type = type(e).__name__
            return (
                f"Tool error ({error_type}): {e}. "
                f"The tool '{fn.__name__}' failed. Try a different approach."
            )
    return wrapper


# --- 2. Exponential backoff with tenacity -------------------------------------

class RateLimitError(Exception):
    pass

class ServiceUnavailableError(Exception):
    pass


def _classify_http_error(status_code: int) -> Exception | None:
    """Map HTTP status codes to exception types."""
    if status_code == 429:
        return RateLimitError(f"Rate limited (429)")
    if status_code in (503, 504, 502):
        return ServiceUnavailableError(f"Service unavailable ({status_code})")
    return None


@retry(
    retry=retry_if_exception_type((RateLimitError, ServiceUnavailableError,
                                    requests.exceptions.Timeout,
                                    requests.exceptions.ConnectionError)),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    stop=stop_after_attempt(4),
    reraise=True,
)
def _fetch_with_retry(url: str, params: dict | None = None) -> dict:
    """HTTP GET with automatic retry on transient errors."""
    resp = requests.get(url, params=params, timeout=8)
    err  = _classify_http_error(resp.status_code)
    if err:
        raise err
    resp.raise_for_status()
    return resp.json()


# --- 3. Fallback chain --------------------------------------------------------

@tool
@safe_tool
def search_with_fallback(query: str) -> str:
    """
    Search the web for information. Uses Tavily (primary) with a fallback
    to a free search API if Tavily is unavailable.
    """
    # Primary: Tavily
    try:
        from tavily import TavilyClient
        client  = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        results = client.search(query, max_results=3)
        articles = results.get("results", [])
        if articles:
            return "\n\n".join(f"[{i+1}] {r['title']}\n{r['content'][:300]}"
                               for i, r in enumerate(articles))
    except Exception as primary_err:
        logger.warning(f"Primary search failed: {primary_err}. Trying fallback.")

    # Fallback: DuckDuckGo Instant Answer API (free, no key)
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1},
            timeout=8,
        )
        data    = resp.json()
        summary = data.get("AbstractText", "")
        if summary:
            return f"DuckDuckGo summary: {summary}"
        topics = [t.get("Text", "") for t in data.get("RelatedTopics", [])[:3] if "Text" in t]
        if topics:
            return "Related: " + " | ".join(topics)
    except Exception as fallback_err:
        logger.error(f"Fallback search also failed: {fallback_err}")

    return f"Search unavailable for '{query}'. Please try again later."


# --- 4. Circuit breaker -------------------------------------------------------

class CircuitBreaker:
    """
    Simple circuit breaker: after `max_failures` consecutive failures,
    stop calling the tool for `reset_timeout` seconds.
    """

    def __init__(self, max_failures: int = 3, reset_timeout: int = 60):
        self.max_failures  = max_failures
        self.reset_timeout = reset_timeout
        self.failures      = 0
        self.open_until    = 0.0   # epoch time when circuit resets

    def __call__(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> str:
            now = time.time()

            if self.failures >= self.max_failures:
                if now < self.open_until:
                    remaining = int(self.open_until - now)
                    return (
                        f"Tool '{fn.__name__}' is temporarily unavailable "
                        f"(circuit open; retrying in ~{remaining}s). "
                        "Use an alternative approach."
                    )
                # Reset circuit
                self.failures = 0

            try:
                result = fn(*args, **kwargs)
                self.failures = 0   # success resets counter
                return result
            except Exception as e:
                self.failures += 1
                if self.failures >= self.max_failures:
                    self.open_until = now + self.reset_timeout
                    logger.error(f"Circuit opened for '{fn.__name__}' after {self.failures} failures")
                return f"Tool error: {e}. Failure {self.failures}/{self.max_failures}."

        return wrapper


notification_breaker = CircuitBreaker(max_failures=3, reset_timeout=120)

@tool
@safe_tool
@notification_breaker
def send_notification_resilient(title: str, message: str) -> str:
    """Send a push notification via Pushover with circuit breaker protection."""
    resp = requests.post(
        "https://api.pushover.net/1/messages.json",
        data={
            "token":   os.getenv("PUSHOVER_APP_TOKEN"),
            "user":    os.getenv("PUSHOVER_USER_KEY"),
            "title":   title,
            "message": message,
        },
        timeout=10,
    )
    if resp.status_code != 200:
        raise requests.HTTPError(response=resp)
    return f"Notification '{title}' sent successfully."


# --- 5. Timeout decorator -----------------------------------------------------

def with_timeout(seconds: int):
    """Kill a tool call after N seconds (thread-based, Windows-compatible)."""
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> str:
            result_holder: list[Any] = [None]
            error_holder:  list[Any] = [None]
            done = Event()

            def target():
                try:
                    result_holder[0] = fn(*args, **kwargs)
                except Exception as e:
                    error_holder[0] = e
                finally:
                    done.set()

            t = Thread(target=target, daemon=True)
            t.start()
            finished = done.wait(timeout=seconds)

            if not finished:
                return f"Error: tool '{fn.__name__}' timed out after {seconds}s."
            if error_holder[0]:
                return f"Tool error: {error_holder[0]}"
            return str(result_holder[0])

        return wrapper
    return decorator


@tool
@safe_tool
@with_timeout(seconds=15)
def slow_analysis_tool(text: str) -> str:
    """Perform a slow analysis (simulated). Times out after 15 seconds."""
    # Simulating work
    time.sleep(2)
    return f"Analysis complete: '{text[:50]}' — identified 3 key themes."


# --- Agent with resilient tools -----------------------------------------------

resilient_tools = [search_with_fallback, send_notification_resilient, slow_analysis_tool]

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Handle tool errors gracefully and suggest alternatives."),
    ("human",      "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent    = create_tool_calling_agent(llm, resilient_tools, prompt)
executor = AgentExecutor(agent=agent, tools=resilient_tools, verbose=True, max_iterations=6)


# --- Demo ---------------------------------------------------------------------

def run_demo():
    print("\n" + "="*64)
    print("  Day 3 – Failure & Retry Design Demo")
    print("="*64)

    print("\n[Test 1: Normal operation with fallback search]")
    r = executor.invoke({"input": "Search for the latest trends in AI agent reliability."})
    print(f"  -> {r['output'][:300]}")

    print("\n[Test 2: Timeout demo]")
    result = slow_analysis_tool.invoke({"text": "The ReAct pattern is widely used in production agents."})
    print(f"  -> {result}")

    print("\n[Test 3: Circuit breaker state]")
    print(f"  Notification failures: {notification_breaker.failures}/{notification_breaker.max_failures}")


if __name__ == "__main__":
    run_demo()
