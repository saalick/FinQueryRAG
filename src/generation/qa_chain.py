import logging
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from src.retrieval.retriever import FAISSMMRRetriever
from src.utils.config import OPENAI_LLM_MODEL, OPENAI_API_KEY

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a quantitative research assistant. Answer questions using ONLY the provided context from financial papers, backtest reports, and market data. Always cite your sources. If the context doesn't contain the answer, say so clearly. Use precise financial terminology."""

CONTEXT_TEMPLATE = """Use the following context to answer the question. Each context block may include a source (document name) and page or row reference.

{context}

Question: {question}

Provide your answer, then list sources as: [Source: <document>, Page/Row: <number>]."""


def _format_docs(docs: List[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "N/A")
        parts.append(f"[{i}] (Source: {source}, Page/Row: {page})\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


class RAGOutput(TypedDict):
    answer: str
    sources: List[Dict[str, Any]]
    confidence: str


def _parse_sources_from_answer(answer: str, docs: List[Document]) -> List[Dict[str, Any]]:
    """Build source list from retrieved docs for attribution."""
    return [
        {
            "source": d.metadata.get("source", "unknown"),
            "page": d.metadata.get("page", "N/A"),
            "snippet": d.page_content[:300] + ("..." if len(d.page_content) > 300 else ""),
        }
        for d in docs
    ]


def _extract_confidence_from_answer(answer: str) -> str:
    """Placeholder: could use a small model or regex to extract confidence; for now return 'high' if sources present."""
    if not answer.strip():
        return "none"
    if "does not contain" in answer.lower() or "I don't have" in answer.lower():
        return "low"
    return "high"


def build_qa_chain(retriever: FAISSMMRRetriever) -> Any:
    """
    Build RAG chain: retrieve -> format context -> LLM -> parse.
    Returns a runnable that takes {"question": str} and returns dict with answer, sources, confidence.
    """
    llm = ChatOpenAI(
        model=OPENAI_LLM_MODEL,
        openai_api_key=OPENAI_API_KEY,
        temperature=0,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", CONTEXT_TEMPLATE),
    ])

    def run_rag(inputs: dict) -> RAGOutput:
        question = inputs["question"]
        docs = retriever.invoke(question)
        context = _format_docs(docs)
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})
        sources = _parse_sources_from_answer(answer, docs)
        confidence = _extract_confidence_from_answer(answer)
        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
        }

    return run_rag


def invoke_qa(
    question: str,
    retriever: FAISSMMRRetriever,
) -> RAGOutput:
    """One-shot RAG query returning answer, sources, and confidence."""
    chain = build_qa_chain(retriever)
    return chain({"question": question})
