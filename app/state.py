from typing import TypedDict, Optional, List


class AgentState(TypedDict):
    """
    Shared state passed between all nodes in the LangGraph workflow.
    """
    user_query: str
    route: Optional[str]              # "math" | "search" | "rag" | "llm"
    retrieved_docs: Optional[List[str]]  # chunks returned by RAG
    tool_output: Optional[str]        # raw output from whichever tool ran
    final_answer: Optional[str]       # polished answer sent to user
    error: Optional[str]              # holds any error message
