"""Configuration and environment for FinQueryRAG."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env from project root (parent of src)
_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")


def _get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(key, default)
    return value.strip() if value else default


# API keys
OPENAI_API_KEY: Optional[str] = _get_env("OPENAI_API_KEY")

# Model config
OPENAI_EMBEDDING_MODEL: str = _get_env("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
OPENAI_LLM_MODEL: str = _get_env("OPENAI_LLM_MODEL") or "gpt-4"

# Chunking
CHUNK_SIZE: int = int(_get_env("CHUNK_SIZE") or "1000")
CHUNK_OVERLAP: int = int(_get_env("CHUNK_OVERLAP") or "200")

# Retrieval
RETRIEVAL_TOP_K: int = int(_get_env("RETRIEVAL_TOP_K") or "5")
MMR_FETCH_K: int = int(_get_env("MMR_FETCH_K") or "20")
MMR_LAMBDA: float = float(_get_env("MMR_LAMBDA") or "0.5")

# Paths
PROJECT_ROOT: Path = _project_root
DATA_DIR: Path = PROJECT_ROOT / "data"
PAPERS_DIR: Path = DATA_DIR / "papers"
BACKTESTS_DIR: Path = DATA_DIR / "backtests"
MARKET_DATA_DIR: Path = DATA_DIR / "market_data"
FAISS_INDEX_PATH: Path = PROJECT_ROOT / (_get_env("FAISS_INDEX_PATH") or ".faiss_index")


def validate_config() -> None:
    """Raise if required config (e.g. API key) is missing."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your OpenAI API key."
        )
