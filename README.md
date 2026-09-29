# RAG Q&A System

Ask questions about your own documents and get answers grounded in them, with citations back to the exact passages used.

Everything runs locally. [Ollama](https://ollama.com) serves the LLM and the embedding model, ChromaDB stores the vectors, FastAPI exposes the pipeline as a REST API, and Streamlit provides a chat UI that streams answers as they're generated. You don't need an API key or a cloud account.

[![CI](https://github.com/Prajjwal-21/ragQ-Asystem/actions/workflows/ci.yml/badge.svg)](https://github.com/Prajjwal-21/ragQ-Asystem/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-1.0+-1C3C3C?logo=langchain&logoColor=white)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-FF6F00)](https://trychroma.com)
[![Ollama](https://img.shields.io/badge/Ollama-local-000000?logo=ollama&logoColor=white)](https://ollama.com)

![Chat UI answering a question about the sample document, with the three cited source passages expanded](docs/screenshot.png)

## Features

- **Upload PDF, TXT and Markdown** from the UI or the API. Files are chunked, embedded and indexed on upload.
- **Streaming, cited answers.** Tokens appear as the model generates them, and every answer lists the chunks it came from, with file and page.
- **Multi-turn chat.** Follow-up questions like *"tell me more about that"* are rewritten into standalone queries using the conversation history. History is stored in SQLite, so it survives restarts.
- **Three retrieval strategies** you switch with env flags: plain vector search, hybrid BM25 + vector, and cross-encoder re-ranking.
- **Self-diagnosing.** `/health` reports whether Ollama is reachable and which models still need pulling, and the UI shows the exact `ollama pull` command.
- **Measured, not guessed.** A local LLM-as-judge evaluation compares the retrieval strategies on faithfulness, correctness and retrieval quality (see [Evaluation](#evaluation)).
- **One-command deploy.** `docker compose up` starts Ollama, pulls the models, then starts the API and UI.

## How it works

```mermaid
flowchart LR
    subgraph Ingest
        U["Upload<br/>PDF · TXT · MD"] --> L["Load<br/>PyPDFLoader / TextLoader"]
        L --> S["Split<br/>1000 chars, 200 overlap"]
        S --> E["Embed<br/>nomic-embed-text"]
        E --> V[("ChromaDB")]
    end

    subgraph Ask
        Q["Question<br/>+ session_id"] --> H{"Prior<br/>history?"}
        H -- yes --> RW["LLM rewrites it as<br/>a standalone question"]
        H -- no --> R
        RW --> R["Retrieve top-k<br/>basic · hybrid · re-ranked"]
        V -.-> R
        R --> G["llama3.2 answers<br/>from retrieved chunks"]
        G --> A["Streamed answer<br/>+ sources"]
    end
```

**Ingestion.** An uploaded file is saved to `data/uploads/`, loaded (one document per PDF page), and split with LangChain's `RecursiveCharacterTextSplitter`. Every chunk is tagged with a `source_id` of the form `<filename-stem>_<8-char path hash>`, for example `sample_3f9a1c2e`. Uploading the same file again replaces its old chunks, so you don't get duplicates.

**Answering.** If the session already has history, the LLM first turns the new question into a standalone query. The retriever then fetches the most relevant chunks. They go into a prompt that tells the model to answer only from that context and to say it doesn't know when the context isn't enough.

### Retrieval strategies

| Strategy | Enable with | What it does |
|---|---|---|
| **Basic** (default) | nothing | Top-`RETRIEVER_K` similarity search in ChromaDB |
| **Hybrid** | `ENABLE_HYBRID_SEARCH=true` | BM25 keyword search plus vector search through LangChain's `EnsembleRetriever` (weights 0.4 / 0.6), fused with weighted Reciprocal Rank Fusion. Helps with exact terms, names and acronyms |
| **Re-ranked** | `ENABLE_RERANKING=true` | Re-scores the candidates with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2` by default) and keeps the top `RERANKER_TOP_N`. Improves precision but adds latency |

The two flags can be combined. With both set, the hybrid results are re-ranked.

## Engineering notes

A few decisions that aren't obvious from the feature list:

- **The retriever is cached and rebuilt only when documents change.** Hybrid search builds a BM25 index over every chunk, and the cross-encoder takes seconds to load. Both happen once, not per question. Ingesting or deleting a document invalidates the cache, and a lock keeps concurrent requests from rebuilding it twice.
- **Errors propagate instead of being swallowed.** When Ollama fails, `/ask` returns a 500 with the real reason, `/ask/stream` sends an `error` event, and nothing is written to the chat history. A fake "sorry" answer never ends up stored as part of the conversation.
- **Blocking work stays off the event loop.** The routes are plain `def` functions, so FastAPI runs LLM and ChromaDB calls in its thread pool instead of stalling every other request.
- **Uploads are sanitized.** Only the base filename is kept, so `../../x.md` can't write outside the upload directory. Uploads are read only up to the size limit, not in full.
- **Hybrid search honours `RETRIEVER_K`.** LangChain's `EnsembleRetriever` returns the fused *union* of its retrievers' results, so hybrid mode was quietly handing the LLM up to twice the configured number of chunks. The evaluation surfaced this; the fused ranking is now cut to k.
- **Every generation is capped.** `LLM_MAX_TOKENS` bounds each answer. While building the evaluation, a small model was observed generating 23,000+ tokens for a single reply and holding Ollama's only slot the whole time; without a cap one bad request stalls every other one.
- **The models are injectable.** `RAGChain(llm=..., embeddings=...)` defaults to Ollama, but the tests pass in fake models. The real splitter, ChromaDB and LangChain chains then run end-to-end in CI without a GPU or an Ollama server.

## Quick start

### Option A: Docker Compose

Requires Docker with Compose v2.

```bash
git clone https://github.com/Prajjwal-21/ragQ-Asystem.git
cd ragQ-Asystem
docker compose up --build -d
```

The first start downloads `llama3.2` (about 2 GB) and `nomic-embed-text`, so it takes a while (about 9 minutes on a home connection). The API and UI start once the models are ready. Later starts are fast because the models are cached in a Docker volume. Follow progress with `docker compose logs -f ollama-pull`.

| Service | URL |
|---|---|
| Chat UI | http://localhost:8501 |
| API docs (Swagger) | http://localhost:8000/docs |

If port 8501 or 8000 is taken, set `UI_PORT` or `API_PORT`, for example `UI_PORT=8502 docker compose up -d`. The bundled Ollama is only reachable inside Docker's network, so it doesn't conflict with an Ollama you already run. Documents and chat history live in Docker volumes and survive restarts; `docker compose down -v` wipes them.

To use a different model, set `LLM_MODEL=...` in your shell or `.env` before `docker compose up`.

**On macOS, use the Ollama you already have.** Ollama inside Docker can't use the Apple GPU. On an M2, one answer took 73 s from the bundled Ollama and 1.4 s from the host's. To run only the API and UI in Docker against the host's Ollama:

```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
docker compose -f docker-compose.yml -f docker-compose.host-ollama.yml up -d --build api frontend
```

### Option B: Run locally

Requires Python 3.11+ and [Ollama](https://ollama.com).

```bash
git clone https://github.com/Prajjwal-21/ragQ-Asystem.git
cd ragQ-Asystem

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
make install                       # or: pip install -r requirements.txt -r frontend/requirements.txt

ollama pull llama3.2
ollama pull nomic-embed-text

cp .env.example .env               # the defaults work as-is

make api                           # terminal 1: API on :8000
make ui                            # terminal 2: UI on :8501
```

Open http://localhost:8501. Upload a file from the sidebar (you can use [data/sample_docs/sample.txt](data/sample_docs/sample.txt)) and start asking questions.

Run `make help` to list every command.

## API

Interactive docs are at http://localhost:8000/docs while the server is running.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | `status` is `ok` or `degraded`. Also returns the models, document count, Ollama reachability and `missing_models` |
| `POST` | `/upload` | Upload a file as multipart field `file`. Returns `source_id` and `chunk_count` |
| `POST` | `/ask` | JSON body `{"question": "...", "session_id": "..."}`. `session_id` is optional; send it to keep history |
| `POST` | `/ask/stream` | Same body as `/ask`. Streams the answer as newline-delimited JSON (see below) |
| `GET` | `/documents` | List indexed documents: `name` (the ID), `filename`, `chunk_count` |
| `DELETE` | `/documents/{name}` | Delete a document's chunks. `name` is the ID from `/documents`, **not** the filename |
| `GET` | `/sessions/{session_id}` | A conversation's stored messages, oldest first |
| `DELETE` | `/sessions/{session_id}` | Forget a conversation |

Upload limits: `.pdf`, `.txt` and `.md` only (otherwise **415**), at most `MAX_FILE_SIZE_MB` (otherwise **413**).

### Examples

```bash
# Upload
curl -X POST http://localhost:8000/upload -F "file=@data/sample_docs/sample.txt"
# → {"message": "Successfully ingested 'sample.txt'", "source_id": "sample_3f9a1c2e", "chunk_count": ...}

# Ask with conversation memory
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is deep learning?", "session_id": "my-session"}'

# Stream the answer (-N turns off curl's buffering)
curl -N -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How is it different from classic ML?", "session_id": "my-session"}'

# List, then delete using the name from the list
curl http://localhost:8000/documents
curl -X DELETE http://localhost:8000/documents/sample_3f9a1c2e
```

`/ask` returns:

```json
{
  "question": "What is deep learning?",
  "answer": "Deep learning is a subset of machine learning that uses ...",
  "sources": [
    { "document": "data/uploads/sample.txt", "page": null, "content": "Deep learning, a further subset ..." }
  ],
  "timestamp": "2026-01-01T12:00:00Z"
}
```

`page` is set for PDFs and is 0-based (the UI shows it 1-based). It is `null` for text files.

`/ask/stream` sends one JSON object per line: first the sources, then the answer in pieces, then a final event.

```
{"type": "sources", "sources": [...]}
{"type": "token", "content": "Deep"}
{"type": "token", "content": " learning is"}
...
{"type": "done"}
```

If generation fails partway through, the last line is `{"type": "error", "detail": "..."}` instead of `done`.

## Configuration

Settings come from environment variables or a `.env` file (see [.env.example](.env.example)). They are loaded by [src/config.py](src/config.py).

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `LLM_MODEL` | `llama3.2` | Chat model used for answering and for rewriting follow-ups |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model. If you change it, re-index (delete `chroma_db/`) |
| `LLM_TEMPERATURE` | `0.7` | Generation temperature |
| `LLM_MAX_TOKENS` | `1024` | Upper bound on the length of each generated answer |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Where the vector index is stored |
| `COLLECTION_NAME` | `documents` | ChromaDB collection |
| `CHUNK_SIZE` | `1000` | Chunk size in characters |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks in characters |
| `RETRIEVER_K` | `5` | Chunks retrieved per question |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Hugging Face cross-encoder, downloaded on first use |
| `RERANKER_TOP_N` | `3` | Chunks kept after re-ranking |
| `UPLOAD_DIR` | `./data/uploads` | Where uploaded files are saved |
| `MAX_FILE_SIZE_MB` | `50` | Upload size limit |
| `SESSION_DB_PATH` | `./data/sessions.db` | SQLite file for chat history |
| `CORS_ORIGINS` | `["*"]` | Allowed browser origins, as a JSON list |
| `ENABLE_HYBRID_SEARCH` | `false` | Turn on BM25 + vector retrieval |
| `ENABLE_RERANKING` | `false` | Turn on cross-encoder re-ranking |
| `API_URL` | `http://localhost:8000` | Frontend only: where the UI finds the API |

## Project structure

```
├── api/
│   ├── main.py               # FastAPI app, CORS, startup hook
│   ├── routes.py             # All endpoints
│   ├── schemas.py            # Pydantic request/response models
│   └── dependencies.py       # RAGChain and session store providers
├── src/
│   ├── config.py             # Settings (pydantic-settings)
│   ├── document_processor.py # Loading + chunking
│   ├── embeddings.py         # Ollama embeddings
│   ├── llm.py                # Ollama chat model + health check
│   ├── vectorstore.py        # ChromaDB add / delete / list
│   ├── retriever.py          # Basic, hybrid and re-ranked retrievers
│   ├── rag_chain.py          # Ingest, ask and stream pipeline
│   └── session_store.py      # SQLite chat history
├── frontend/app.py           # Streamlit chat UI
├── eval/                     # LLM-as-judge evaluation and benchmarks
├── tests/                    # pytest suite (API, pipeline, UI)
├── data/sample_docs/         # Sample document for trying things out
├── .github/workflows/ci.yml  # Lint, test, Docker build
├── Dockerfile                # API image (multi-stage, CPU torch, non-root)
├── Dockerfile.frontend       # UI image
├── docker-compose.yml        # Ollama + model pull + API + UI
├── docker-compose.host-ollama.yml  # Variant using the host's Ollama
└── Makefile                  # Common commands (make help)
```

## Testing

```bash
make dev     # install test/lint tools and the pre-commit hook
make test    # run the suite with coverage
make lint    # ruff lint + format check (same as CI)
```

The suite covers the API, the RAG pipeline and the Streamlit UI, and none of it needs Ollama:

- **Evaluation metric tests** check the scoring rules in [eval/judge.py](eval/judge.py) with a scripted stub judge.
- **API and pipeline tests** run the real splitter, ChromaDB and LangChain chains, with a fake LLM and fake embeddings injected. They check ingestion, citations, re-ingestion, deletion, follow-up rewriting, streaming, retriever caching, error propagation, upload limits and path traversal.
- **UI tests** run [frontend/app.py](frontend/app.py) headless with Streamlit's `AppTest` against mocked HTTP responses.
- **`tests/test_integration.py`** asks a real question against a real Ollama server. It skips itself when Ollama or the models aren't available (as in CI). Run it alone with `make test-integration`.

CI runs lint, the test suite and a Docker build on every push and pull request.

## Evaluation

```bash
make eval                          # or run the three scripts below
python -m eval.evaluate_rag        # quality: judged answers for each retrieval strategy
python -m eval.benchmark           # speed: ingestion time + query latency per strategy
python -m eval.chunking_analysis   # chunk size/overlap: 500/50, 500/100, 1000/200, 2000/400
```

Each script indexes [data/sample_docs/sample.txt](data/sample_docs/sample.txt) into its own throwaway Chroma directory, so your main index isn't touched. Results go to [eval/results/](eval/results/) as JSON and Markdown.

`evaluate_rag` answers the 20 questions in [eval/eval_dataset.json](eval/eval_dataset.json) with each strategy. Three of them are deliberately unanswerable from the document (for example *"How many parameters does LLaMA have?"*), to check that the system declines instead of inventing an answer. Every strategy passes the LLM the same number of chunks (4), and answers are generated at temperature 0 so runs are reproducible.

### Results

`llama3.2` answering and judging, on an Apple M2 ([full report](eval/results/evaluation_results.md)):

| | Basic | Hybrid | Re-ranked |
|---|---|---|---|
| Faithfulness | 0.84 | 0.81 | 0.86 |
| Answer correctness | 0.72 | 0.73 | 0.73 |
| Context precision | 0.41 | 0.41 | 0.36 |
| Context recall | 0.79 | 0.79 | 0.77 |
| False refusals (of 17 answerable) | 1 | 1 | 1 |
| Correct refusals (of 3 unanswerable) | 3 | 3 | 3 |
| Median latency per answer | 1.8 s | 2.6 s | 3.2 s |

What this shows:

- **No hallucinations on the trap questions.** Every strategy declined all three unanswerable questions, and only one answerable question was wrongly refused. The same question was refused by all three strategies: *"Why might RAG be preferred over a standalone LLM?"*, where the answer is spread across sentences.
- **On this corpus the strategies are statistically indistinguishable, and Basic is fastest.** The quality differences are a few points, within the noise of 20 questions and a 3B judge. Hybrid and re-ranking add latency without a measurable gain here. They are built for larger, keyword-heavy corpora, which this single 2.4 KB document doesn't exercise. That's why Basic is the default.
- **Precision is low by construction.** Each question is answered by one or two sentences, and 4 chunks of about 300 characters are always passed on, so most chunks are extra context.

### How answers are judged

A local LLM judge ([eval/judge.py](eval/judge.py)) scores each answer. Every score is the share of yes/no verdicts, so each number can be traced back to individual decisions in `evaluation_results.json`.

| Metric | Question it answers |
|---|---|
| Faithfulness | What share of the answer's claims does the retrieved context support? |
| Answer correctness | What share of the ground-truth claims does the answer state? For an unanswerable question, 1 if it declines and 0 if it answers. |
| Context precision | What share of the retrieved chunks help answer the question? |
| Context recall | What share of the ground-truth claims appear in the retrieved chunks? |
| False refusals | How often it says "I don't know" when the answer *is* in the document |
| Correct refusals | How often it declines an unanswerable question |

The first version used [RAGAS](https://docs.ragas.io), but with a 3B local judge it didn't work. Its free-form JSON prompts made `llama3.2` return unparseable text, or keep generating (23,000+ tokens for one verdict, observed in Ollama's logs) until every call timed out. The judge here keeps the same metric definitions but constrains the model:

- **Schema-constrained output.** Ollama compiles each Pydantic schema into a grammar, so the judge can only emit valid JSON, and length limits in the schema bound how much it can generate.
- **Quote first.** Before each verdict the judge copies the sentence it relies on. Without that step, `llama3.2` rejected claims that appeared word for word in the evidence. On a labelled check, relevance verdicts went from 2/5 to 6/6 correct.
- **Deterministic refusal detection.** "I don't know" answers are detected with a phrase match, because the 3B model couldn't classify them reliably.

## Limitations

- **No authentication.** Anyone who can reach the API can read and delete documents. Put it behind a reverse proxy with auth before exposing it beyond your machine.
- **A single shared index.** All users and sessions search the same document collection.
- **A small judge and a small test set.** The default judge is the same 3B model that writes the answers, and it still makes mistakes: in one audited case it marked 3 of 4 correct claims as unsupported. With 20 questions over one short document, differences of a few points between strategies are within noise. For more trustworthy numbers, use a larger judge (`JUDGE_MODEL=qwen2.5:7b make eval`) and a larger dataset.

## Roadmap

- [ ] DOCX, CSV and web page ingestion
- [ ] Authentication and per-user document collections
- [ ] Migrate the loaders off `langchain-community`, which is being sunset
- [ ] Prometheus metrics

## License

[MIT](LICENSE)
