from app.rag.vectorstore import get_chroma_client, query_collection
from app.config import HEALTH_COLLECTION, LAW_COLLECTION, TOP_K_RESULTS


def retrieve_relevant_chunks(query: str, n_results: int = TOP_K_RESULTS) -> tuple[list[str], str]:
    """
    Search both health and law collections.
    Returns (list_of_chunks, source_collection_name).
    """
    client = get_chroma_client()

    try:
        health_col = client.get_collection(HEALTH_COLLECTION)
        health_docs = query_collection(health_col, query, n_results)
    except Exception:
        health_docs = []

    try:
        law_col = client.get_collection(LAW_COLLECTION)
        law_docs = query_collection(law_col, query, n_results)
    except Exception:
        law_docs = []

    # Combine results; prefer whichever set is more populated
    if health_docs and law_docs:
        all_docs = health_docs + law_docs
        source = "health + law"
    elif health_docs:
        all_docs = health_docs
        source = "health"
    elif law_docs:
        all_docs = law_docs
        source = "law"
    else:
        all_docs = []
        source = "none"

    return all_docs[:n_results], source
