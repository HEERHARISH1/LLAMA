from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

from app.graph import run_graph
from app.config import API_HOST, API_PORT

app = FastAPI(
    title="Agentic RAGBot API",
    description="LangGraph-powered chatbot with Math, Search, RAG, and LLM tools.",
    version="1.0.0",
)

# Allow Streamlit frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request / Response Models ----------

class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    query: str
    route: str
    response: str
    retrieved_sources: Optional[List[str]] = None
    error: Optional[str] = None


# ---------- Endpoints ----------

@app.get("/health")
def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "message": "Agentic RAGBot is running."}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Accept a user query, run it through the LangGraph workflow,
    and return the route, response, and any retrieved sources.
    """
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        state = run_graph(request.query.strip())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {str(e)}")

    return ChatResponse(
        query=request.query,
        route=state.get("route") or "unknown",
        response=state.get("final_answer") or "No response generated.",
        retrieved_sources=state.get("retrieved_docs") or None,
        error=state.get("error") or None,
    )


# ---------- Entry point ----------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=API_HOST, port=API_PORT, reload=True)
