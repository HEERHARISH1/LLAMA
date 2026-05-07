import os
from dotenv import load_dotenv

load_dotenv()

# -----------------------------------------------------------
# Model Configuration - change these to swap models easily
# -----------------------------------------------------------
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "llama3")
RESPONSE_MODEL = os.getenv("RESPONSE_MODEL", "mistral")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# -----------------------------------------------------------
# Embedding Configuration
# -----------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# -----------------------------------------------------------
# ChromaDB Configuration
# -----------------------------------------------------------
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
HEALTH_COLLECTION = "health_docs"
LAW_COLLECTION = "law_docs"

# -----------------------------------------------------------
# Data Paths
# -----------------------------------------------------------
HEALTH_DATA_DIR = os.getenv("HEALTH_DATA_DIR", "./data/health")
LAW_DATA_DIR = os.getenv("LAW_DATA_DIR", "./data/law")

# -----------------------------------------------------------
# RAG Configuration
# -----------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "3"))

# -----------------------------------------------------------
# API Configuration
# -----------------------------------------------------------
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# -----------------------------------------------------------
# Search Configuration
# -----------------------------------------------------------
SEARCH_MAX_RESULTS = int(os.getenv("SEARCH_MAX_RESULTS", "3"))
