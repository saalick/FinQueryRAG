"""
Load and chunk financial PDFs and research papers.
Uses PyPDF2 and pdfplumber with metadata: source filename, page number, document type.
"""

import logging
from pathlib import Path
from typing import Iterator

import pdfplumber
from langchain_core.documents import Document

from src.utils.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.ingestion.preprocessor import clean_text, chunk_text

logger = logging.getLogger(__name__)

DOC_TYPE = "paper"


def load_pdf(path: Path) -> list[Document]:
    """
    Load a single PDF and return list of Documents with page-level content and metadata.
    """
    if not path.suffix.lower() == ".pdf":
        raise ValueError(f"Expected .pdf file, got {path.suffix}")
    if not path.exists():
        raise FileNotFoundError(str(path))

    docs: list[Document] = []
    try:
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if not text or not text.strip():
                    continue
                cleaned = clean_text(text)
                if not cleaned.strip():
                    continue
                docs.append(
                    Document(
                        page_content=cleaned,
                        metadata={
                            "source": path.name,
                            "source_path": str(path.resolve()),
                            "page": i,
                            "document_type": DOC_TYPE,
                        },
                    )
                )
        logger.info("Loaded PDF %s: %d pages", path.name, len(docs))
    except Exception as e:
        logger.exception("Failed to load PDF %s: %s", path, e)
        raise
    return docs


def load_and_chunk_pdf(path: Path) -> list[Document]:
    """
    Load PDF and return chunks using RecursiveCharacterTextSplitter settings.
    Each chunk keeps metadata: source, page, document_type; page may refer to start page.
    """
    raw_docs = load_pdf(path)
    if not raw_docs:
        return []

    # Combine page contents with page markers for chunking, then chunk
    full_text = "\n\n".join(d.page_content for d in raw_docs)
    page_breaks = []
    offset = 0
    for d in raw_docs:
        page_breaks.append((offset, d.metadata["page"]))
        offset += len(d.page_content) + 2  # +2 for "\n\n"

    chunks = chunk_text(full_text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    result: list[Document] = []
    for chunk in chunks:
        start = chunk.metadata.get("start_index", 0)
        page = 1
        for start_boundary, p in page_breaks:
            if start >= start_boundary:
                page = p
        result.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    "source": raw_docs[0].metadata["source"],
                    "source_path": raw_docs[0].metadata["source_path"],
                    "page": page,
                    "document_type": DOC_TYPE,
                },
            )
        )
    return result


def load_pdfs_from_directory(directory: Path) -> Iterator[Document]:
    """Yield chunked documents from all PDFs in directory."""
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.pdf")):
        try:
            for doc in load_and_chunk_pdf(path):
                yield doc
        except Exception as e:
            logger.warning("Skipping PDF %s: %s", path.name, e)
