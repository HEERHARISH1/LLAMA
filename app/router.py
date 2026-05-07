import json
import re
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import ROUTER_MODEL, OLLAMA_BASE_URL
from app.state import AgentState
from app.prompts.router_prompt import ROUTER_SYSTEM_PROMPT


def parse_route(text: str) -> str:
    """Extract the route value from LLM JSON output."""
    # Try direct JSON parse first
    try:
        data = json.loads(text.strip())
        return data.get("route", "llm")
    except json.JSONDecodeError:
        pass

    # Fallback: regex search for "route": "value"
    match = re.search(r'"route"\s*:\s*"(\w+)"', text)
    if match:
        return match.group(1)

    # Last resort: keyword scan
    text_lower = text.lower()
    for keyword in ["math", "search", "rag", "llm"]:
        if keyword in text_lower:
            return keyword

    return "llm"


def router_node(state: AgentState) -> AgentState:
    """
    LangGraph node: calls the router LLM to classify the user query
    and sets state['route'].
    """
    query = state["user_query"]

    try:
        llm = ChatOllama(
            model=ROUTER_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )

        messages = [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]

        response = llm.invoke(messages)
        route = parse_route(response.content)

        # Validate route is one of the allowed values
        if route not in {"math", "search", "rag", "llm"}:
            route = "llm"

        return {**state, "route": route}

    except Exception as e:
        # If router fails, fall back to LLM tool
        return {**state, "route": "llm", "error": f"Router error: {str(e)}"}


def route_decision(state: AgentState) -> str:
    """
    Conditional edge function for LangGraph.
    Returns the name of the next node to visit.
    """
    return state.get("route", "llm")
