
import logging
import sys
from pathlib import Path

import streamlit as st

# Project root for imports
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.utils.config import (
    BACKTESTS_DIR,
    MARKET_DATA_DIR,
    PAPERS_DIR,
    validate_config,
    FAISS_INDEX_PATH,
)
from src.ingestion.pdf_loader import load_and_chunk_pdf
from src.ingestion.csv_loader import load_and_chunk_csv
from src.embeddings.vector_store import (
    get_or_create_vector_store,
    load_faiss_index,
    create_faiss_index,
    add_to_faiss_index,
    index_exists,
    get_index_dir,
)
from src.retrieval.retriever import get_retriever
from src.generation.qa_chain import invoke_qa

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

# Page config — dark theme
st.set_page_config(
    page_title="FinQueryRAG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark theme
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
    }
    .main .block-container {
        padding-top: 1.5rem;
        max-width: 900px;
    }
    [data-testid="stSidebar"] {
        background-color: #1a1d24;
    }
    .stChatMessage {
        background-color: #1a1d24;
        border-radius: 8px;
        padding: 1rem;
    }
    [data-testid="stChatMessage"] > div:first-child {
        background-color: #262730 !important;
    }
    .source-card {
        background-color: #262730;
        border-radius: 6px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .confidence-high { color: #4ade80; }
    .confidence-low { color: #f87171; }
    h1 { color: #f0f2f6; }
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_data_dirs() -> None:
    for d in (PAPERS_DIR, BACKTESTS_DIR, MARKET_DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_index_path() -> Path:
    return Path(FAISS_INDEX_PATH) if isinstance(FAISS_INDEX_PATH, str) else FAISS_INDEX_PATH


def load_vector_store():
    """Load or create vector store; store in session_state."""
    if "vector_store" in st.session_state:
        return st.session_state.vector_store
    index_path = get_index_path()
    if index_exists(index_path):
        vs = load_faiss_index(index_path)
        if vs is not None:
            st.session_state.vector_store = vs
            return vs
    st.session_state.vector_store = None
    return None


def ingest_uploaded_files(uploaded_pdfs, uploaded_csvs) -> int:
    """Ingest uploaded files into the vector store; return number of docs added."""
    documents = []
    for f in uploaded_pdfs or []:
        path = PAPERS_DIR / f.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f.getvalue())
        try:
            docs = load_and_chunk_pdf(path)
            documents.extend(docs)
        except Exception as e:
            st.error(f"Failed to load PDF {f.name}: {e}")
            logger.exception("PDF load failed for %s", f.name)
    for f in uploaded_csvs or []:
        path = BACKTESTS_DIR / f.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f.getvalue())
        try:
            docs = load_and_chunk_csv(path)
            documents.extend(docs)
        except Exception as e:
            st.error(f"Failed to load CSV {f.name}: {e}")
            logger.exception("CSV load failed for %s", f.name)
    if not documents:
        return 0
    index_path = get_index_path()
    index_path.mkdir(parents=True, exist_ok=True)
    existing = load_faiss_index(index_path)
    if existing is not None:
        add_to_faiss_index(existing, documents, index_path)
        if "vector_store" in st.session_state:
            st.session_state.vector_store = load_faiss_index(index_path)
    else:
        create_faiss_index(documents, index_path)
        st.session_state.vector_store = load_faiss_index(index_path)
    return len(documents)


def list_ingested_sources() -> list[tuple[str, str]]:
    """List source names from the persisted index (from pkl). Not perfect but best-effort."""
    try:
        import pickle
        index_path = get_index_path()
        pkl_path = index_path / "index.pkl"
        if not pkl_path.exists():
            return []
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        # docstore may have doc.metadata
        if hasattr(data, "docstore") and hasattr(data.docstore, "_dict"):
            sources = set()
            for doc in data.docstore._dict.values():
                if hasattr(doc, "metadata") and doc.metadata.get("source"):
                    sources.add((doc.metadata["source"], doc.metadata.get("document_type", "unknown")))
            return sorted(sources)
    except Exception as e:
        logger.warning("Could not list ingested sources: %s", e)
    return []


def clear_index() -> None:
    index_path = get_index_path()
    for name in ("index.faiss", "index.pkl"):
        p = index_path / name
        if p.exists():
            p.unlink()
    if "vector_store" in st.session_state:
        del st.session_state.vector_store
    st.session_state.messages = []


def main() -> None:
    ensure_data_dirs()
    try:
        validate_config()
    except ValueError as e:
        st.error(str(e))
        st.info("Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar
    with st.sidebar:
        st.title("📊 FinQueryRAG")
        st.caption("RAG research assistant for financial papers & data")
        st.divider()

        st.subheader("Upload documents")
        uploaded_pdfs = st.file_uploader(
            "PDFs (papers, whitepapers)",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_upload",
        )
        uploaded_csvs = st.file_uploader(
            "CSVs (backtests, market data)",
            type=["csv"],
            accept_multiple_files=True,
            key="csv_upload",
        )
        if st.button("Ingest uploaded files"):
            if not uploaded_pdfs and not uploaded_csvs:
                st.warning("Upload at least one PDF or CSV.")
            else:
                with st.spinner("Ingesting..."):
                    n = ingest_uploaded_files(uploaded_pdfs, uploaded_csvs)
                st.success(f"Ingested {n} chunks.")
                st.rerun()

        st.divider()
        st.subheader("Ingested documents")
        sources = list_ingested_sources()
        if sources:
            for name, doc_type in sources[:50]:
                st.caption(f"• {name} ({doc_type})")
            if len(sources) > 50:
                st.caption(f"... and {len(sources) - 50} more")
        else:
            if index_exists(get_index_path()):
                st.caption("(Index exists; source list unavailable)")
            else:
                st.caption("No documents ingested yet.")

        st.divider()
        if st.button("Clear index", type="secondary"):
            clear_index()
            st.success("Index cleared.")
            st.rerun()

    # Main: chat
    st.header("Chat")
    for msg in st.session_state.messages:
        role = msg["role"]
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            if msg.get("sources"):
                with st.expander("Sources"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"**{s.get('source', 'unknown')}** — Page/Row: {s.get('page', 'N/A')}"
                        )
                        st.caption(s.get("snippet", "")[:200] + "...")
            if msg.get("confidence"):
                st.caption(f"Confidence: {msg['confidence']}")

    if prompt := st.chat_input("Ask about your financial documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        vs = load_vector_store()
        if vs is None:
            with st.chat_message("assistant"):
                st.error("No index loaded. Upload and ingest PDFs/CSVs in the sidebar first.")
            st.session_state.messages.append({
                "role": "assistant",
                "content": "No index loaded. Please ingest documents first.",
                "sources": [],
                "confidence": "none",
            })
        else:
            retriever = get_retriever(vs)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        out = invoke_qa(prompt, retriever)
                        st.markdown(out["answer"])
                        with st.expander("Sources"):
                            for s in out["sources"]:
                                st.markdown(
                                    f"**{s.get('source', 'unknown')}** — Page/Row: {s.get('page', 'N/A')}"
                                )
                                st.caption(s.get("snippet", "")[:300] + ("..." if len(s.get("snippet", "")) > 300 else ""))
                        st.caption(f"Confidence: {out['confidence']}")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": out["answer"],
                            "sources": out["sources"],
                            "confidence": out["confidence"],
                        })
                    except Exception as e:
                        st.error(f"Error: {e}")
                        logger.exception("QA invocation failed")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": str(e),
                            "sources": [],
                            "confidence": "none",
                        })


if __name__ == "__main__":
    main()
