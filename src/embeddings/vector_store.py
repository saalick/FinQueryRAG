"""
FAISS vector store: OpenAI embeddings, persistence to disk, similarity search.
Supports incremental addition of documents.
"""

import logging
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from src.utils.config import (
    FAISS_INDEX_PATH,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_API_KEY,
)

logger = logging.getLogger(__name__)


def get_embeddings() -> OpenAIEmbeddings:
    """Return OpenAI embeddings model."""
    return OpenAIEmbeddings(
        model=OPENAI_EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )


def get_index_dir() -> Path:
    """Return path to FAISS index directory; create if needed."""
    p = Path(FAISS_INDEX_PATH)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_faiss_index(index_path: Optional[Path] = None) -> Optional[FAISS]:
    """
    Load existing FAISS index from disk if present.
    Returns None if index does not exist or cannot be loaded.
    """
    base = index_path or get_index_dir()
    # FAISS saves index.faiss and index.pkl
    if not (base / "index.faiss").exists():
        return None
    try:
        embeddings = get_embeddings()
        vector_store = FAISS.load_local(
            str(base),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("Loaded FAISS index from %s", base)
        return vector_store
    except Exception as e:
        logger.warning("Could not load FAISS index from %s: %s", base, e)
        return None


def create_faiss_index(
    documents: List[Document],
    index_path: Optional[Path] = None,
) -> FAISS:
    """
    Create a new FAISS index from documents and persist to disk.
    """
    if not documents:
        raise ValueError("Cannot create index from empty document list")
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(documents, embeddings)
    save_path = index_path or get_index_dir()
    vector_store.save_local(str(save_path))
    logger.info("Created and saved FAISS index with %d documents to %s", len(documents), save_path)
    return vector_store


def add_to_faiss_index(
    vector_store: FAISS,
    documents: List[Document],
    index_path: Optional[Path] = None,
) -> FAISS:
    """
    Add documents to an existing FAISS index and save.
    """
    if not documents:
        return vector_store
    vector_store.add_documents(documents)
    save_path = index_path or get_index_dir()
    vector_store.save_local(str(save_path))
    logger.info("Added %d documents to FAISS index and saved to %s", len(documents), save_path)
    return vector_store


def get_or_create_vector_store(
    documents: Optional[List[Document]] = None,
    index_path: Optional[Path] = None,
) -> VectorStore:
    """
    Load existing FAISS index, or create one from provided documents.
    If documents are provided and an index exists, documents are added incrementally.
    """
    path = index_path or get_index_dir()
    existing = load_faiss_index(path)
    if existing is not None:
        if documents:
            return add_to_faiss_index(existing, documents, path)
        return existing
    if documents:
        return create_faiss_index(documents, path)
    raise ValueError(
        "No existing FAISS index found and no documents provided. "
        "Ingest documents first or create an index with initial documents."
    )


def index_exists(index_path: Optional[Path] = None) -> bool:
    """Check if a persisted FAISS index exists."""
    base = index_path or get_index_dir()
    return (base / "index.faiss").exists()
