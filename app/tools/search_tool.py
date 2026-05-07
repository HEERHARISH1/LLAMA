from langchain_community.tools import DuckDuckGoSearchRun
from app.state import AgentState
from app.config import SEARCH_MAX_RESULTS


def search_node(state: AgentState) -> AgentState:
    """LangGraph node: searches the web using DuckDuckGo."""
    query = state["user_query"]

    try:
        search = DuckDuckGoSearchRun()
        raw_results = search.run(query)

        # Trim the result to avoid overly verbose output
        if len(raw_results) > 1500:
            raw_results = raw_results[:1500] + "..."

        return {
            **state,
            "tool_output": raw_results,
            "final_answer": raw_results,
        }

    except Exception as e:
        error_msg = f"Search failed: {str(e)}. Please try again later."
        return {
            **state,
            "tool_output": error_msg,
            "final_answer": error_msg,
            "error": str(e),
        }
