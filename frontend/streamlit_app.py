import streamlit as st
import requests
import json

# ---------- Page Config ----------
st.set_page_config(
    page_title="Agentic RAGBot",
    page_icon="🤖",
    layout="wide",
)

# ---------- Constants ----------
API_BASE_URL = "http://localhost:8000"

ROUTE_LABELS = {
    "math": "Math Tool",
    "search": "Online Search",
    "rag": "Health/Law RAG",
    "llm": "Direct LLM",
    "unknown": "Unknown",
}

ROUTE_COLORS = {
    "math": "#4CAF50",
    "search": "#2196F3",
    "rag": "#FF9800",
    "llm": "#9C27B0",
    "unknown": "#607D8B",
}

# ---------- Session State ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.title("Agentic RAGBot")
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown(
        """
        Your query is automatically routed to the best tool:

        - **Math Tool** — Arithmetic, algebra, equations
        - **Online Search** — Current events, real-time info
        - **Health/Law RAG** — Medical & legal questions
        - **Direct LLM** — General knowledge & chat
        """
    )
    st.markdown("---")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### API Status")
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=3)
        if health.status_code == 200:
            st.success("API is online")
        else:
            st.error("API returned non-200")
    except Exception:
        st.error("API is offline. Start FastAPI first.")

# ---------- Main Chat Area ----------
st.title("Agentic RAGBot")
st.caption("Powered by LangGraph | Ollama | ChromaDB")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            route = msg.get("route", "unknown")
            label = ROUTE_LABELS.get(route, route)
            color = ROUTE_COLORS.get(route, "#607D8B")
            st.markdown(
                f'<span style="background-color:{color};color:white;padding:2px 8px;'
                f'border-radius:12px;font-size:0.75em;font-weight:bold;">{label}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(msg["content"])

            # Show retrieved sources if RAG was used
            if msg.get("retrieved_docs"):
                with st.expander("Retrieved Context", expanded=False):
                    for i, doc in enumerate(msg["retrieved_docs"], 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.text(doc)
                        st.markdown("---")
        else:
            st.markdown(msg["content"])

# ---------- User Input ----------
user_input = st.chat_input("Ask me anything...")

if user_input:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Call FastAPI
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/chat",
                    json={"query": user_input},
                    timeout=120,
                )

                if response.status_code == 200:
                    data = response.json()
                    route = data.get("route", "unknown")
                    answer = data.get("response", "No response.")
                    retrieved_docs = data.get("retrieved_sources") or []
                    error = data.get("error")

                    label = ROUTE_LABELS.get(route, route)
                    color = ROUTE_COLORS.get(route, "#607D8B")

                    st.markdown(
                        f'<span style="background-color:{color};color:white;padding:2px 8px;'
                        f'border-radius:12px;font-size:0.75em;font-weight:bold;">{label}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(answer)

                    if error:
                        st.warning(f"Note: {error}")

                    if retrieved_docs:
                        with st.expander("Retrieved Context", expanded=False):
                            for i, doc in enumerate(retrieved_docs, 1):
                                st.markdown(f"**Chunk {i}:**")
                                st.text(doc)
                                st.markdown("---")

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "route": route,
                        "retrieved_docs": retrieved_docs,
                    })

                else:
                    error_detail = response.json().get("detail", "Unknown error")
                    st.error(f"API error {response.status_code}: {error_detail}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"Error: {error_detail}",
                        "route": "unknown",
                    })

            except requests.exceptions.ConnectionError:
                msg = "Cannot connect to FastAPI. Make sure it is running on port 8000."
                st.error(msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg,
                    "route": "unknown",
                })
            except requests.exceptions.Timeout:
                msg = "Request timed out. The model may be slow — try again."
                st.error(msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg,
                    "route": "unknown",
                })
            except Exception as e:
                msg = f"Unexpected error: {str(e)}"
                st.error(msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": msg,
                    "route": "unknown",
                })
