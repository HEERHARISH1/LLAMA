import os
import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import (
    HEALTH_DATA_DIR,
    LAW_DATA_DIR,
    HEALTH_COLLECTION,
    LAW_COLLECTION,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from app.rag.vectorstore import (
    get_chroma_client,
    get_or_create_collection,
    add_documents_to_collection,
)


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv"}

# Max rows to sample from CSV to keep ingestion time reasonable
CSV_MAX_ROWS = 2000


def load_csv_as_documents(file_path: Path) -> list:
    """
    Load a CSV file and convert each row into a Document.
    Handles the Healthcare Patient-Doctor Conversation CSV format.
    """
    try:
        import pandas as pd
    except ImportError:
        print("[ERROR] pandas not installed. Run: pip install pandas")
        return []

    try:
        df = pd.read_csv(str(file_path))
        print(f"[INFO] CSV shape: {df.shape}, columns: {list(df.columns)}")

        docs = []
        # Sample rows to keep ingestion fast
        sample_df = df.head(CSV_MAX_ROWS)

        for idx, row in sample_df.iterrows():
            # Combine all columns into a single text block
            parts = []
            for col in df.columns:
                val = str(row[col]).strip()
                if val and val.lower() not in ("nan", "none", ""):
                    parts.append(f"{col}: {val}")
            text = "\n".join(parts)
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source_file": str(file_path), "row": idx}
                ))

        print(f"[OK] Loaded {len(docs)} rows from CSV: {file_path.name}")
        return docs
    except Exception as e:
        print(f"[ERROR] Failed to load CSV {file_path.name}: {e}")
        return []


def load_documents(directory: str) -> list:
    """Load all supported documents from a directory."""
    docs = []
    path = Path(directory)
    if not path.exists():
        print(f"[WARN] Directory not found: {directory}")
        return docs

    for file_path in path.rglob("*"):
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            continue
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(file_path))
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["source_file"] = str(file_path)
                docs.extend(loaded)
                print(f"[OK] Loaded: {file_path.name}")
            elif suffix == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["source_file"] = str(file_path)
                docs.extend(loaded)
                print(f"[OK] Loaded: {file_path.name}")
            elif suffix == ".docx":
                from langchain_community.document_loaders import Docx2txtLoader
                loader = Docx2txtLoader(str(file_path))
                loaded = loader.load()
                for doc in loaded:
                    doc.metadata["source_file"] = str(file_path)
                docs.extend(loaded)
                print(f"[OK] Loaded: {file_path.name}")
            elif suffix == ".csv":
                loaded = load_csv_as_documents(file_path)
                docs.extend(loaded)
        except Exception as e:
            print(f"[ERROR] Failed to load {file_path.name}: {e}")

    return docs


def chunk_documents(docs: list) -> list:
    """Split documents into smaller chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def make_doc_id(text: str, index: int) -> str:
    """Create a deterministic ID from text content to avoid duplicate ingestion."""
    content_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
    return f"doc_{index}_{content_hash}"


def ingest_directory(data_dir: str, collection_name: str):
    """Full ingestion pipeline for one data directory into one ChromaDB collection."""
    print(f"\n--- Ingesting [{collection_name}] from {data_dir} ---")

    docs = load_documents(data_dir)
    if not docs:
        print(f"[WARN] No documents found in {data_dir}. Skipping.")
        return

    chunks = chunk_documents(docs)
    print(f"[INFO] Total chunks: {len(chunks)}")

    client = get_chroma_client()
    collection = get_or_create_collection(client, collection_name)

    # Get existing IDs to avoid re-ingestion
    existing_ids = set(collection.get()["ids"])

    texts, metadatas, ids = [], [], []
    for i, chunk in enumerate(chunks):
        doc_id = make_doc_id(chunk.page_content, i)
        if doc_id in existing_ids:
            continue
        texts.append(chunk.page_content)
        metadatas.append(chunk.metadata)
        ids.append(doc_id)

    if not texts:
        print("[INFO] All documents already ingested. Nothing new to add.")
        return

    print(f"[INFO] Adding {len(texts)} new chunks to ChromaDB...")
    add_documents_to_collection(collection, texts, metadatas, ids)
    print(f"[OK] Ingestion complete for [{collection_name}].")


def run_ingestion():
    """Ingest both health and law datasets."""
    ingest_directory(HEALTH_DATA_DIR, HEALTH_COLLECTION)
    ingest_directory(LAW_DATA_DIR, LAW_COLLECTION)
    print("\n[DONE] All datasets ingested successfully.")


if __name__ == "__main__":
    run_ingestion()
