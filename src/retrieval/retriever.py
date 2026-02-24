"""
LangChain retriever with MMR diversity and source attribution.
Top-k similarity search with k=5 and MMR for diverse results.
"""

import logging
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_community.vectorstores import FAISS

from src.utils.config import MMR_FETCH_K, MMR_LAMBDA, RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)


class FAISSMMRRetriever(BaseRetriever):
    """
    Retriever that uses FAISS similarity search with MMR (Maximal Marginal Relevance)
    for diversity, and returns documents with source attribution (source, page).
    """

    vector_store: FAISS
    k: int = RETRIEVAL_TOP_K
    fetch_k: int = MMR_FETCH_K
    mmr_lambda: float = MMR_LAMBDA
    search_type: str = "mmr"

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        if self.search_type == "mmr":
            docs = self.vector_store.max_marginal_relevance_search(
                query,
                k=self.k,
                fetch_k=self.fetch_k,
                lambda_mult=self.mmr_lambda,
            )
        else:
            docs = self.vector_store.similarity_search(query, k=self.k)
        return self._ensure_metadata(docs)

    @staticmethod
    def _ensure_metadata(docs: List[Document]) -> List[Document]:
        """Ensure each document has source and page in metadata for attribution."""
        result: List[Document] = []
        for d in docs:
            meta = dict(d.metadata)
            if "source" not in meta:
                meta["source"] = "unknown"
            if "page" not in meta:
                meta["page"] = 0
            result.append(Document(page_content=d.page_content, metadata=meta))
        return result


def get_retriever(
    vector_store: FAISS,
    k: int = RETRIEVAL_TOP_K,
    fetch_k: int = MMR_FETCH_K,
    mmr_lambda: float = MMR_LAMBDA,
) -> FAISSMMRRetriever:
    """Build retriever from FAISS vector store with MMR."""
    return FAISSMMRRetriever(
        vector_store=vector_store,
        k=k,
        fetch_k=fetch_k,
        mmr_lambda=mmr_lambda,
    )
