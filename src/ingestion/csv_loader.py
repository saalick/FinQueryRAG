

import logging
from pathlib import Path
from typing import Iterator

import pandas as pd
from langchain_core.documents import Document

from src.utils.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.ingestion.preprocessor import clean_text, chunk_text

logger = logging.getLogger(__name__)

DOC_TYPE_BACKTEST = "backtest"
DOC_TYPE_MARKET = "market_data"

# Expected columns for backtest CSV (optional; we accept any CSV)
BACKTEST_COLUMNS = {"date", "strategy", "entry_price", "exit_price", "pnl", "win", "loss"}


def _infer_document_type(path: Path, df: pd.DataFrame) -> str:
    """Infer document type from path or columns."""
    name_lower = path.name.lower()
    if "backtest" in name_lower or "backtest" in path.parts:
        return DOC_TYPE_BACKTEST
    cols_lower = {c.lower() for c in df.columns}
    if BACKTEST_COLUMNS.intersection(cols_lower):
        return DOC_TYPE_BACKTEST
    if any(x in cols_lower for x in ("open", "high", "low", "close", "volume")):
        return DOC_TYPE_MARKET
    return DOC_TYPE_MARKET  # default


def _dataframe_to_document(
    df: pd.DataFrame,
    source: str,
    source_path: str,
    document_type: str,
) -> Document:
    """Turn a DataFrame into a single Document with table-like text and metadata."""
    # Format as readable text (e.g. for embedding and retrieval)
    text = df.to_string(index=False)
    cleaned = clean_text(text)
    return Document(
        page_content=cleaned,
        metadata={
            "source": source,
            "source_path": source_path,
            "page": 0,  # CSV has no page; use 0 or "N/A"
            "document_type": document_type,
            "rows": len(df),
            "columns": list(df.columns),
        },
    )


def load_csv(path: Path) -> Document:
    """
    Load a single CSV and return one Document (full table) with metadata.
    """
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected .csv file, got {path.suffix}")
    if not path.exists():
        raise FileNotFoundError(str(path))

    try:
        df = pd.read_csv(path)
    except Exception as e:
        logger.exception("Failed to read CSV %s: %s", path, e)
        raise

    if df.empty:
        logger.warning("CSV %s is empty", path.name)
        return Document(
            page_content="(empty file)",
            metadata={
                "source": path.name,
                "source_path": str(path.resolve()),
                "page": 0,
                "document_type": _infer_document_type(path, df),
            },
        )

    doc_type = _infer_document_type(path, df)
    doc = _dataframe_to_document(
        df,
        source=path.name,
        source_path=str(path.resolve()),
        document_type=doc_type,
    )
    logger.info("Loaded CSV %s: %d rows, type=%s", path.name, len(df), doc_type)
    return doc


def load_and_chunk_csv(path: Path) -> list[Document]:
    """
    Load CSV and split into chunks (by row groups or by text chunks) with metadata.
    """
    doc = load_csv(path)
    if not doc.page_content.strip() or doc.page_content == "(empty file)":
        return []

    chunks = chunk_text(
        doc.page_content,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    result: list[Document] = []
    for i, chunk in enumerate(chunks):
        result.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    **doc.metadata,
                    "page": i + 1,  # use chunk index as "page" for CSV
                },
            )
        )
    return result


def load_csvs_from_directory(directory: Path, document_type: str | None = None) -> Iterator[Document]:
    """
    Yield chunked documents from all CSVs in directory.
    document_type: if set, overrides inference (backtest or market_data).
    """
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.csv")):
        try:
            for doc in load_and_chunk_csv(path):
                if document_type:
                    doc.metadata["document_type"] = document_type
                yield doc
        except Exception as e:
            logger.warning("Skipping CSV %s: %s", path.name, e)
