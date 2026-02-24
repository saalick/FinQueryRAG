"""
Text cleaning and chunking strategy for financial documents.
Uses RecursiveCharacterTextSplitter (chunk_size=1000, overlap=200).
"""

import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.config import CHUNK_OVERLAP, CHUNK_SIZE


def clean_text(text: str) -> str:
    """
    Clean raw text: normalize whitespace, remove excessive newlines, strip.
    """
    if not text:
        return ""
    # Collapse multiple spaces/newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    separators: List[str] | None = None,
) -> List[Document]:
    """
    Split text into chunks using RecursiveCharacterTextSplitter.
    Returns list of Document with page_content and metadata containing start_index.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.create_documents([text])
    return chunks
