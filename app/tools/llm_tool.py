from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from app.state import AgentState
from app.config import RESPONSE_MODEL, OLLAMA_BASE_URL


def llm_node(state: AgentState) -> AgentState:
    """
    LangGraph node: answers the query directly using the LLM's own knowledge.
    Used for general questions, explanations, coding help, creative tasks, etc.
    """
    query = state["user_query"]

    try:
        llm = ChatOllama(
            model=RESPONSE_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.7,
        )

        system_msg = SystemMessage(
            content=(
                "You are a helpful, knowledgeable assistant. "
                "Answer the user's question clearly and concisely using your own knowledge. "
                "Do not make up facts. If you are uncertain, say so."
            )
        )
        human_msg = HumanMessage(content=query)

        response = llm.invoke([system_msg, human_msg])
        answer = response.content.strip()

        return {
            **state,
            "tool_output": answer,
            "final_answer": answer,
        }

    except Exception as e:
        error_msg = f"LLM error: {str(e)}. Make sure Ollama is running with the {RESPONSE_MODEL} model."
        return {
            **state,
            "tool_output": error_msg,
            "final_answer": error_msg,
            "error": str(e),
        }
