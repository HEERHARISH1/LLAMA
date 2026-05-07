import os
import chromadb
from sentence_transformers import SentenceTransformer

from app.config import (
    CHROMA_PERSIST_DIR,
    HEALTH_COLLECTION,
    LAW_COLLECTION,
    EMBEDDING_MODEL,
)


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a persistent ChromaDB client."""
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)


def get_embedding_model() -> SentenceTransformer:
    """Return a loaded sentence-transformer embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL)


def get_or_create_collection(client: chromadb.PersistentClient, name: str):
    """Get an existing collection or create it if it doesn't exist."""
    return client.get_or_create_collection(name=name)


def add_documents_to_collection(collection, texts: list[str], metadatas: list[dict], ids: list[str]):
    """Embed and add documents to a ChromaDB collection."""
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False).tolist()
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )


def query_collection(collection, query_text: str, n_results: int = 3) -> list[str]:
    """
    Query a ChromaDB collection and return the top-k matching document chunks.
    """
    model = get_embedding_model()
    query_embedding = model.encode([query_text], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas"],
    )

    docs = results.get("documents", [[]])[0]
    return docs if docs else []
