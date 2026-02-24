# FinQueryRAG

**RAG-based research assistant for querying financial papers, backtest results, and market data using natural language.**

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-Orchestration-green.svg)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Store-orange.svg)
![OpenAI](https://img.shields.io/badge/OpenAI-Embeddings%20%26%20GPT--4-412991.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)

---

## Architecture

```mermaid
flowchart TB
    subgraph Ingestion
        PDF[PDF Loader]
        CSV[CSV Loader]
        PRE[Preprocessor]
        PDF --> PRE
        CSV --> PRE
    end

    subgraph Vector Store
        EMB[OpenAI Embeddings]
        FAISS[(FAISS Index)]
        PRE --> EMB
        EMB --> FAISS
    end

    subgraph Retrieval
        RET[MMR Retriever]
        FAISS --> RET
    end

    subgraph Generation
        QA[QA Chain]
        GPT[GPT-4]
        RET --> QA
        QA --> GPT
    end

    User[User Query] --> RET
    GPT --> Response[Answer + Sources]
    Response --> User
```

**Flow:** Documents (PDFs, CSVs) are loaded, cleaned, and chunked → embedded with OpenAI → stored in FAISS. User questions are embedded, retrieved via MMR → passed to GPT-4 with context → answer and source citations returned.

---

## Tech Stack

| Component        | Technology                          |
|-----------------|--------------------------------------|
| Orchestration   | LangChain                            |
| Vector store    | FAISS                                |
| Embeddings      | OpenAI `text-embedding-3-small`      |
| LLM             | OpenAI GPT-4                         |
| Frontend        | Streamlit                            |
| PDF ingestion   | PyPDF2 / pdfplumber                  |
| Data            | pandas (CSV parsing)                 |
| Config          | python-dotenv                        |

---

## Installation

1. **Clone and enter the project**
   ```bash
   cd FinQueryRAG
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

5. **Generate sample PDFs (optional)**
   ```bash
   python scripts/generate_sample_pdfs.py
   ```
   This creates placeholder research PDFs in `data/papers/`.

---

## Usage

1. **Start the app**
   ```bash
   streamlit run app.py
   ```

2. **Ingest documents**
   - Use the **sidebar** to upload PDFs (papers, whitepapers) and/or CSVs (backtest results, OHLCV data).
   - Click **Ingest uploaded files** to chunk, embed, and add them to the FAISS index (or create it).

3. **Ask questions**
   - Type in the chat input. The assistant answers using only the ingested context and cites **Sources** (document name, page/row).
   - Expand **Sources** on each response to see which chunks were used.

4. **Clear index**
   - Use **Clear index** in the sidebar to remove the FAISS index and start over.

### Screenshots

<!-- Add a screenshot of the Streamlit UI here -->
_Screenshot placeholder: Chat interface with sidebar (upload, ingested docs, clear index) and main area with message history and expandable Sources._

---

## Adding Your Own Documents

- **PDFs:** Place in `data/papers/` or upload via the sidebar. Supported: research papers, whitepapers, strategy docs.
- **Backtest CSVs:** Place in `data/backtests/` or upload. Expected columns (optional): `date`, `strategy`, `entry_price`, `exit_price`, `pnl`, `win`, `loss`.
- **Market data CSVs:** Place in `data/market_data/` or upload. OHLCV columns (`open`, `high`, `low`, `close`, `volume`) are detected automatically.

Chunking uses `RecursiveCharacterTextSplitter` (chunk size 1000, overlap 200). Metadata (source filename, page/row, document type) is preserved for citations.

---

## Environment Variables

| Variable                  | Description                          | Default                    |
|---------------------------|--------------------------------------|----------------------------|
| `OPENAI_API_KEY`          | OpenAI API key (required)            | —                          |
| `OPENAI_EMBEDDING_MODEL`  | Embedding model                      | `text-embedding-3-small`   |
| `OPENAI_LLM_MODEL`        | Chat model                           | `gpt-4`                    |
| `CHUNK_SIZE`              | Text chunk size                      | `1000`                     |
| `CHUNK_OVERLAP`           | Chunk overlap                        | `200`                      |
| `RETRIEVAL_TOP_K`         | Number of docs to retrieve           | `5`                        |
| `FAISS_INDEX_PATH`        | Directory for FAISS index            | `.faiss_index`             |

---

## Project Structure

```
FinQueryRAG/
├── app.py                    # Streamlit frontend
├── src/
│   ├── ingestion/            # PDF/CSV loaders, preprocessor
│   ├── embeddings/           # FAISS vector store
│   ├── retrieval/            # MMR retriever
│   ├── generation/           # RAG QA chain
│   └── utils/                # config (env, paths)
├── data/
│   ├── papers/               # Sample PDFs (run script to generate)
│   ├── backtests/            # sample_backtest.csv
│   └── market_data/         # sample_ohlcv.csv
├── scripts/
│   └── generate_sample_pdfs.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## License

MIT.
