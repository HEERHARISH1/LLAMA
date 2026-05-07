from langgraph.graph import StateGraph, END

from app.state import AgentState
from app.router import router_node, route_decision
from app.tools.math_tool import math_node
from app.tools.search_tool import search_node
from app.tools.rag_tool import rag_node
from app.tools.llm_tool import llm_node


def build_graph() -> StateGraph:
    """
    Build and compile the LangGraph workflow.

    Flow:
        START -> router_node -> (conditional) -> math / search / rag / llm -> END
    """
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("router", router_node)
    graph.add_node("math", math_node)
    graph.add_node("search", search_node)
    graph.add_node("rag", rag_node)
    graph.add_node("llm", llm_node)

    # Entry point
    graph.set_entry_point("router")

    # Conditional edge from router to the correct tool node
    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "math": "math",
            "search": "search",
            "rag": "rag",
            "llm": "llm",
        },
    )

    # All tool nodes go straight to END
    graph.add_edge("math", END)
    graph.add_edge("search", END)
    graph.add_edge("rag", END)
    graph.add_edge("llm", END)

    return graph.compile()


# Singleton compiled graph (imported by main.py and streamlit)
rag_graph = build_graph()


def run_graph(user_query: str) -> AgentState:
    """
    Invoke the compiled LangGraph workflow with a user query.
    Returns the final state dict.
    """
    initial_state: AgentState = {
        "user_query": user_query,
        "route": None,
        "retrieved_docs": None,
        "tool_output": None,
        "final_answer": None,
        "error": None,
    }
    result = rag_graph.invoke(initial_state)
    return result
