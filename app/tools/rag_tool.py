from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from app.state import AgentState
from app.config import RESPONSE_MODEL, OLLAMA_BASE_URL, TOP_K_RESULTS
from app.rag.retriever import retrieve_relevant_chunks


def rag_node(state: AgentState) -> AgentState:
    """
    LangGraph node: retrieves relevant document chunks from ChromaDB
    and uses the LLM to generate a grounded answer.
    """
    query = state["user_query"]

    # Step 1: Retrieve relevant context
    try:
        docs, source = retrieve_relevant_chunks(query, n_results=TOP_K_RESULTS)
    except Exception as e:
        docs, source = [], "none"

    if not docs:
        # No documents found in the vector store
        no_docs_msg = (
            "I could not find relevant information in the health/law knowledge base. "
            "Please make sure documents have been ingested by running the ingestion script. "
            "You can also try rephrasing your question."
        )
        return {
            **state,
            "retrieved_docs": [],
            "tool_output": no_docs_msg,
            "final_answer": no_docs_msg,
        }

    # Step 2: Build context string
    context = "\n\n---\n\n".join(docs)

    # Step 3: Query LLM with context
    try:
        llm = ChatOllama(
            model=RESPONSE_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.3,
        )

        system_msg = SystemMessage(
            content=(
                "You are a knowledgeable assistant specializing in health and legal topics. "
                "Answer the user's question using ONLY the provided context below. "
                "If the context does not contain enough information to answer fully, say so. "
                "Do not fabricate facts. Be clear and concise.\n\n"
                f"Context:\n{context}"
            )
        )
        human_msg = HumanMessage(content=query)

        response = llm.invoke([system_msg, human_msg])
        answer = response.content.strip()

        return {
            **state,
            "retrieved_docs": docs,
            "tool_output": answer,
            "final_answer": answer,
        }

    except Exception as e:
        error_msg = f"RAG LLM error: {str(e)}. Make sure Ollama is running."
        return {
            **state,
            "retrieved_docs": docs,
            "tool_output": error_msg,
            "final_answer": error_msg,
            "error": str(e),
        }
