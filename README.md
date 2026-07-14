# 📚 RAG Q&A System

> **Ask questions about your documents — answers are grounded in your data using Retrieval-Augmented Generation.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1.0+-1C3C3C?logo=langchain&logoColor=white)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-FF6F00?logo=data:image/svg+xml;base64,&logoColor=white)](https://trychroma.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph Ingestion["📥 Document Ingestion"]
        A["📄 Document Upload\n(PDF · TXT · MD)"] --> B["🔧 Document Processor\n(LangChain Loaders)"]
        B --> C["✂️ Text Splitter\n(Recursive Character)"]
        C --> D["🧬 Embedding Model\n(nomic-embed-text)"]
        D --> E[("🗄️ ChromaDB\nVector Store")]
    end

    subgraph Retrieval["🔍 Query Pipeline"]
        F["❓ User Question"] --> G["🧬 Embedding Model"]
        G --> H["🔎 Semantic Search\n(ChromaDB)"]
        E -.-> H
        H --> I["📋 Retrieved Context\n(Top-K Chunks)"]
        I --> J["🤖 LLM\n(Llama 3.2 via Ollama)"]
        J --> K["💬 Grounded Answer\n+ Source Citations"]
    end

    subgraph Interface["🖥️ User Interface"]
        L["🌐 Streamlit Chat UI"] <--> M["⚡ FastAPI Backend"]
        M <--> E
        M <--> J
    end

    style Ingestion fill:#1a1a2e,stroke:#667eea,color:#fff
    style Retrieval fill:#16213e,stroke:#764ba2,color:#fff
    style Interface fill:#0f3460,stroke:#e94560,color:#fff
```

---

## ✨ Features

| Category | Highlights |
|----------|-----------|
| **Document Processing** | Upload PDF, TXT, and Markdown files; automatic chunking with configurable size & overlap |
| **Vector Storage** | Persistent ChromaDB store with cosine-similarity search |
| **LLM Integration** | Runs fully local via Ollama — no API keys, no cloud dependency |
| **Conversation Memory** | Session-aware chat with `session_id` for multi-turn conversations |
| **Source Citations** | Every answer links back to the exact document chunks it was generated from |
| **Hybrid Search** | Optional BM25 + semantic search fusion for better recall |
| **Re-Ranking** | Optional cross-encoder re-ranker to improve precision |
| **Modern UI** | Beautiful Streamlit chat interface with document management sidebar |
| **REST API** | Clean FastAPI backend with full OpenAPI/Swagger docs |
| **Docker Ready** | One-command deployment with `docker-compose up` |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+**
- **[Ollama](https://ollama.com)** installed and running
- **Docker & Docker Compose** *(optional — for containerised deployment)*

---

### Option 1: Docker Compose (Recommended)

The fastest way to get everything running:

```bash
# Clone the repository
git clone <repo-url>
cd ragqa

# Launch all services (Ollama + API + Frontend)
docker-compose up --build
```

| Service | URL |
|---------|-----|
| Streamlit UI | [http://localhost:8501](http://localhost:8501) |
| FastAPI Docs | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Ollama | [http://localhost:11434](http://localhost:11434) |

> **Note:** On first launch, Docker will pull the Ollama image. You still need to pull models inside the container:
> ```bash
> docker-compose exec ollama ollama pull llama3.2
> docker-compose exec ollama ollama pull nomic-embed-text
> ```

---

### Option 2: Manual Setup

```bash
# 1. Clone and enter the project
git clone <repo-url>
cd ragqa

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull the required Ollama models
ollama pull llama3.2
ollama pull nomic-embed-text

# 5. Copy and configure environment variables
cp .env.example .env
# Edit .env if needed (defaults work out of the box)

# 6. Start the FastAPI backend
uvicorn api.main:app --reload

# 7. In another terminal, start the Streamlit frontend
streamlit run frontend/app.py
```

---

## 📡 API Documentation

The full interactive API docs are available at **[http://localhost:8000/docs](http://localhost:8000/docs)** when the server is running.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health check — returns LLM model, embedding model, and document count |
| `POST` | `/upload` | Upload a document (multipart `file` field) — returns chunk count |
| `POST` | `/ask` | Ask a question (`{ "question": "...", "session_id": "..." }`) — returns answer + sources |
| `GET` | `/documents` | List all indexed documents with chunk counts |
| `DELETE` | `/documents/{doc_name}` | Remove a document and its chunks from the index |

### Example `curl` Commands

```bash
# Health check
curl http://localhost:8000/health

# Upload a document
curl -X POST http://localhost:8000/upload \
  -F "file=@data/sample_docs/sample.txt"

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is deep learning?"}'

# List documents
curl http://localhost:8000/documents

# Delete a document
curl -X DELETE http://localhost:8000/documents/sample.txt
```

---

## ⚙️ Configuration

All configuration is managed via environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `LLM_MODEL` | `llama3.2` | LLM model name |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model name |
| `LLM_TEMPERATURE` | `0.7` | Generation temperature |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB persistence directory |
| `COLLECTION_NAME` | `documents` | ChromaDB collection name |
| `CHUNK_SIZE` | `1000` | Text chunk size (characters) |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `RETRIEVER_K` | `5` | Number of chunks to retrieve |
| `API_HOST` | `0.0.0.0` | API bind address |
| `API_PORT` | `8000` | API port |
| `UPLOAD_DIR` | `./data/uploads` | Directory for uploaded files |
| `MAX_FILE_SIZE_MB` | `50` | Maximum upload file size |
| `ENABLE_RERANKING` | `false` | Enable cross-encoder re-ranking |
| `ENABLE_HYBRID_SEARCH` | `false` | Enable BM25 + semantic hybrid search |

---

## 📂 Project Structure

```
ragqa/
├── api/                        # FastAPI backend
│   ├── __init__.py
│   ├── main.py                 # Application entry point & middleware
│   ├── routes.py               # API endpoint definitions
│   ├── schemas.py              # Pydantic request/response models
│   └── dependencies.py         # Shared dependency injection
│
├── src/                        # Core RAG modules
│   ├── __init__.py
│   ├── config.py               # Pydantic-settings configuration
│   ├── document_processor.py   # Document loading & chunking
│   ├── embeddings.py           # Embedding model wrapper
│   ├── vectorstore.py          # ChromaDB vector store manager
│   ├── retriever.py            # Basic, hybrid & re-ranked retrieval
│   ├── rag_chain.py            # End-to-end RAG orchestration
│   ├── session_store.py        # SQLite-backed persistent sessions
│   └── llm.py                  # LLM client wrapper
│
├── eval/                       # Evaluation & benchmarking
│   ├── __init__.py
│   ├── eval_dataset.json       # 20-question evaluation dataset
│   ├── evaluate_rag.py         # RAGAS evaluation across strategies
│   ├── benchmark.py            # Latency & throughput benchmarks
│   ├── chunking_analysis.py    # Chunk size/overlap analysis
│   └── results/                # Generated reports (JSON + Markdown)
│
├── frontend/                   # Streamlit chat UI
│   └── app.py                  # Main Streamlit application
│
├── tests/                      # Test suite
│   ├── __init__.py
│   ├── conftest.py             # Shared fixtures & mocks
│   ├── test_document_processor.py
│   ├── test_vectorstore.py     # VectorStoreManager CRUD tests
│   ├── test_retriever.py       # RetrieverFactory strategy tests
│   ├── test_rag_chain.py       # RAGChain unit tests
│   └── test_api.py             # FastAPI endpoint tests
│
├── data/
│   ├── sample_docs/            # Sample documents for testing
│   │   └── sample.txt
│   └── uploads/                # User-uploaded documents
│       └── .gitkeep
│
├── Dockerfile                  # Multi-stage backend image
├── Dockerfile.frontend         # Frontend image
├── docker-compose.yml          # Full stack orchestration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore
└── README.md                   # This file
```

---

## 🔬 Advanced Features

### Hybrid Search

When `ENABLE_HYBRID_SEARCH=true`, the system combines:

1. **Semantic search** — cosine similarity on dense embeddings (ChromaDB)
2. **BM25 keyword search** — sparse term-frequency retrieval

Results are fused using Reciprocal Rank Fusion (RRF), improving recall for queries that benefit from exact keyword matching.

### Re-Ranking

When `ENABLE_RERANKING=true`, retrieved chunks are re-scored using a cross-encoder model (`sentence-transformers`). This adds latency but significantly improves precision — the most relevant chunks float to the top.

### Conversation Memory (Persistent)

Each chat session is tracked via a `session_id` and persisted in a **SQLite database** (`data/sessions.db`). Conversation history survives API restarts, so follow-up questions like *"Can you elaborate on that?"* are understood in context even after server downtime.

---

## 📊 Evaluation & Benchmarks

The project includes a comprehensive evaluation framework under `eval/`:

```bash
# RAGAS evaluation across all 3 retrieval strategies (requires Ollama running)
python -m eval.evaluate_rag

# Latency & throughput benchmarks
python -m eval.benchmark

# Chunking strategy analysis (chunk_size × chunk_overlap)
python -m eval.chunking_analysis
```

All results are saved to `eval/results/` as both JSON (machine-readable) and Markdown (human-readable) reports.

### Evaluation Metrics

When RAGAS is installed, the evaluation measures:

| Metric | What It Measures |
|--------|------------------|
| **Faithfulness** | Is the answer grounded in the retrieved context? |
| **Answer Relevancy** | Does the answer address the question? |
| **Context Precision** | Are the retrieved chunks relevant to the question? |
| **Context Recall** | Does the context cover the ground-truth answer? |

When RAGAS is unavailable, proxy metrics (answer rate, context count, latency) are computed instead.

---

## 🧪 Testing

Run the full test suite:

```bash
# All tests with verbose output
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov=api --cov-report=term-missing

# Individual test modules
pytest tests/test_document_processor.py -v  # Document loading & chunking
pytest tests/test_vectorstore.py -v         # ChromaDB CRUD operations
pytest tests/test_retriever.py -v           # Retrieval strategy tests
pytest tests/test_rag_chain.py -v           # RAG pipeline unit tests
pytest tests/test_api.py -v                 # FastAPI endpoint tests
```

> **Note:** Unit tests use mocked LLM/embeddings, so they run without Ollama. API tests use a real RAG chain (requires Ollama).

---

## 🛣️ Future Improvements

- [ ] **Web URL scraping** — index content from web pages
- [ ] **DOCX / CSV / XLSX support** — broader document format coverage
- [ ] **Authentication & multi-tenancy** — per-user document stores
- [ ] **Streaming responses** — token-by-token LLM output via SSE
- [x] **RAGAS evaluation pipeline** — automated retrieval & generation quality metrics
- [x] **Persistent conversation memory** — SQLite-backed session store
- [x] **Performance benchmarks** — ingestion and query latency measurement
- [ ] **GPU acceleration** — CUDA support for local embedding & LLM inference
- [ ] **Prometheus metrics** — observability dashboard for production monitoring

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Built with ❤️ using LangChain, FastAPI, ChromaDB, and Streamlit
</p>
