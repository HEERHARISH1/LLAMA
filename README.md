# Agentic RAGBot

A complete Agentic Retrieval-Augmented Generation (RAG) chatbot built with **LangGraph**, **LangChain**, **Ollama**, **ChromaDB**, and **Streamlit**.

---

## Architecture

```
User Query
    |
    v
Router Agent (llama3)
    |
    v
Conditional Routing
    |
    +---> Math Tool      (sympy)
    |
    +---> Search Tool    (DuckDuckGo)
    |
    +---> RAG Tool       (ChromaDB + mistral)
    |
    +---> LLM Tool       (mistral direct)
    |
    v
Final Response
```

The **Router Agent** (powered by `llama3`) reads the user query and classifies it into one of four categories. A **conditional edge** in LangGraph then routes execution to the correct tool node. The selected tool produces the answer, and the result flows back to the user via FastAPI + Streamlit.

---

## Project Structure

```
project/
|
+-- app/
|   +-- main.py            # FastAPI backend
|   +-- graph.py           # LangGraph workflow (nodes + edges)
|   +-- state.py           # AgentState TypedDict
|   +-- router.py          # Router agent + conditional edge
|   +-- config.py          # All configuration variables
|   |
|   +-- tools/
|   |   +-- math_tool.py   # sympy-based math evaluator
|   |   +-- search_tool.py # DuckDuckGo search
|   |   +-- rag_tool.py    # ChromaDB retrieval + LLM generation
|   |   +-- llm_tool.py    # Direct LLM response
|   |
|   +-- rag/
|   |   +-- ingest.py      # Document ingestion pipeline
|   |   +-- retriever.py   # ChromaDB retrieval logic
|   |   +-- vectorstore.py # ChromaDB client + helpers
|   |
|   +-- prompts/
|       +-- router_prompt.py  # System prompt for router LLM
|
+-- data/
|   +-- health/            # Drop health PDFs/TXT/DOCX here
|   +-- law/               # Drop law PDFs/TXT/DOCX here
|
+-- frontend/
|   +-- streamlit_app.py   # Streamlit chat UI
|
+-- requirements.txt
+-- .env
+-- README.md
```

---

## Prerequisites

- Python 3.10 or higher
- [Ollama](https://ollama.com) installed and running

---

## Step 1 — Install Ollama

Download and install Ollama from: https://ollama.com/download

After installing, start Ollama (it runs as a background service automatically on most systems).

---

## Step 2 — Pull Required Models

Open a terminal and run:

```bash
ollama pull llama3
ollama pull mistral
```

Verify models are available:

```bash
ollama list
```

---

## Step 3 — Set Up Python Environment

```bash
# Navigate to the project root
cd path/to/LLAMA

# Create a virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate

# Activate it (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Step 4 — Configure Environment Variables

The `.env` file is pre-configured with defaults. Edit it to change models or paths:

```env
ROUTER_MODEL=llama3
RESPONSE_MODEL=mistral
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_db
HEALTH_DATA_DIR=./data/health
LAW_DATA_DIR=./data/law
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K_RESULTS=3
API_HOST=0.0.0.0
API_PORT=8000
```

---

## Step 5 — Add Documents (Optional but Recommended)

Place your documents in the appropriate folders:

- **Health documents** → `data/health/` (PDF, TXT, or DOCX)
- **Law documents** → `data/law/` (PDF, TXT, or DOCX)

Pre-built sample datasets are already included:
- `data/health/health_guide.txt` — covers diabetes, hypertension, heart disease, mental health, nutrition
- `data/law/law_guide.txt` — covers tenant rights, employment law, contracts, consumer rights, privacy

---

## Step 6 — Run the Ingestion Pipeline

This step processes documents, creates embeddings, and stores them in ChromaDB.

```bash
# Run from the project root (with venv activated)
python -m app.rag.ingest
```

You should see output like:
```
--- Ingesting [health_docs] from ./data/health ---
[OK] Loaded: health_guide.txt
[INFO] Total chunks: 42
[INFO] Adding 42 new chunks to ChromaDB...
[OK] Ingestion complete for [health_docs].

--- Ingesting [law_docs] from ./data/law ---
[OK] Loaded: law_guide.txt
[INFO] Total chunks: 55
[INFO] Adding 55 new chunks to ChromaDB...
[OK] Ingestion complete for [law_docs].
```

Re-running ingestion is safe — duplicate chunks are automatically skipped.

---

## Step 7 — Start the FastAPI Backend

```bash
# Run from the project root
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Test it is running:
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "ok", "message": "Agentic RAGBot is running."}
```

API documentation is available at: http://localhost:8000/docs

---

## Step 8 — Start the Streamlit Frontend

Open a **new terminal** (keep FastAPI running) and run:

```bash
streamlit run frontend/streamlit_app.py
```

Streamlit will open automatically at: http://localhost:8501

---

## Using the Chatbot

The router automatically selects the right tool. Here are example queries:

| Query | Expected Route |
|-------|---------------|
| `What is sqrt(144)?` | Math Tool |
| `solve x^2 - 4 = 0` | Math Tool |
| `25% of 480` | Math Tool |
| `Who is the current president of France?` | Online Search |
| `Latest AI news` | Online Search |
| `What are symptoms of diabetes?` | Health/Law RAG |
| `What are tenant rights?` | Health/Law RAG |
| `Explain how neural networks work` | Direct LLM |
| `Write a poem about the ocean` | Direct LLM |

---

## API Reference

### POST /chat

**Request:**
```json
{
  "query": "What are the symptoms of diabetes?"
}
```

**Response:**
```json
{
  "query": "What are the symptoms of diabetes?",
  "route": "rag",
  "response": "Symptoms of diabetes include...",
  "retrieved_sources": ["chunk1 text...", "chunk2 text..."],
  "error": null
}
```

### GET /health

```json
{"status": "ok", "message": "Agentic RAGBot is running."}
```

---

## Swapping Models

To use different models, edit `.env`:

```env
# Use a smaller/faster router
ROUTER_MODEL=llama3:8b

# Use a different response model
RESPONSE_MODEL=llama2

# Use a quantized model for lower memory usage
RESPONSE_MODEL=mistral:7b-q4
```

Then restart the FastAPI server.

---

## Troubleshooting

**Ollama not connecting:**
- Make sure Ollama is running: `ollama serve`
- Check the URL in `.env`: `OLLAMA_BASE_URL=http://localhost:11434`

**Model not found:**
- Pull the model first: `ollama pull llama3` and `ollama pull mistral`

**RAG returns no results:**
- Make sure you ran the ingestion script: `python -m app.rag.ingest`
- Check that files exist in `data/health/` and `data/law/`

**ChromaDB errors:**
- Delete the `chroma_db/` folder and re-run ingestion

**Streamlit can't connect to API:**
- Make sure FastAPI is running on port 8000 before starting Streamlit

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Workflow Orchestration | LangGraph |
| LLM Framework | LangChain |
| Local LLM | Ollama (llama3 + mistral) |
| Vector Store | ChromaDB |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Math Engine | sympy |
| Web Search | DuckDuckGo |
| API Backend | FastAPI |
| Frontend | Streamlit |
