"""FastAPI route definitions for the RAG Q&A system.

Endpoints
---------
GET    /health                 – System health check
POST   /upload                 – Upload and ingest a document
POST   /ask                    – Ask a question
POST   /ask/stream             – Ask a question, stream the answer (NDJSON)
GET    /documents              – List indexed documents
DELETE /documents/{name}       – Remove a document by name
GET    /sessions/{session_id}  – Conversation history of a session
DELETE /sessions/{session_id}  – Forget a session

Routes are plain ``def`` functions on purpose: the RAG pipeline is blocking
(LLM calls, ChromaDB, file I/O), so FastAPI runs each request in its thread
pool instead of stalling the event loop.
"""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage

from api.dependencies import get_rag_chain, get_session_store
from api.schemas import (
    AnswerResponse,
    ChatMessage,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    QuestionRequest,
    SessionHistoryResponse,
    SourceInfo,
    UploadResponse,
)
from src.config import get_settings
from src.llm import check_ollama
from src.rag_chain import RAGChain
from src.session_store import SQLiteSessionStore

logger = logging.getLogger(__name__)

router = APIRouter()

# Allowed upload extensions
_ALLOWED_EXTENSIONS: set[str] = {".pdf", ".txt", ".md"}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _load_history(store: SQLiteSessionStore, session_id: str | None) -> list:
    """Return the stored history for *session_id*, or ``[]`` without one."""
    if session_id is None:
        return []
    return store.get_history(session_id)


def _save_turn(
    store: SQLiteSessionStore,
    session_id: str | None,
    question: str,
    answer: str,
) -> None:
    """Persist one question/answer pair when a session is in use."""
    if session_id is None:
        return
    store.append(session_id, HumanMessage(content=question))
    store.append(session_id, AIMessage(content=answer))


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
)
def health_check(
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> HealthResponse:
    """Report the configured models, the number of indexed documents, and
    whether Ollama is reachable with those models pulled.

    Returns 200 with ``status="degraded"`` when Ollama is down or a model is
    missing, so the UI can tell the user exactly what to fix.
    """
    settings = get_settings()
    try:
        document_count = len(rag_chain.list_documents())
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc

    reachable, missing = check_ollama(
        settings.ollama_base_url,
        [settings.llm_model, settings.embedding_model],
    )
    return HealthResponse(
        status="ok" if reachable and not missing else "degraded",
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        document_count=document_count,
        ollama_reachable=reachable,
        missing_models=missing,
    )


# ---------------------------------------------------------------------------
# POST /upload
# ---------------------------------------------------------------------------


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a document",
)
def upload_document(
    file: UploadFile,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> UploadResponse:
    """Accept a file upload, persist it to disk, and ingest it into the
    vector store.

    Supported file types: ``.pdf``, ``.txt``, ``.md``.
    """
    # --- Validate filename / extension ------------------------------------
    # Keep only the final path component so names like "../../x.md" cannot
    # write outside the upload directory.
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file has no filename.",
        )

    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Allowed types: {', '.join(sorted(_ALLOWED_EXTENSIONS))}"
            ),
        )

    # --- Validate file size -----------------------------------------------
    # Read at most one byte past the limit instead of the whole upload.
    settings = get_settings()
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    contents = file.file.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,  # Content Too Large (constant name differs across Starlette versions)
            detail=f"File exceeds the {settings.max_file_size_mb} MB limit.",
        )

    # --- Persist to the upload directory ----------------------------------
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / filename
    file_path.write_bytes(contents)
    logger.info("Saved uploaded file to %s (%d bytes)", file_path, len(contents))

    # --- Ingest into the vector store -------------------------------------
    try:
        result = rag_chain.ingest(str(file_path))
    except Exception as exc:
        logger.exception("Ingestion failed for %s", file_path)
        # Clean up the persisted file on failure
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {exc}",
        ) from exc

    logger.info(
        "Ingested %s — source_id=%s, chunks=%d",
        filename,
        result["source_id"],
        result["chunk_count"],
    )
    return UploadResponse(
        message=f"Successfully ingested '{filename}'",
        source_id=result["source_id"],
        chunk_count=result["chunk_count"],
    )


# ---------------------------------------------------------------------------
# POST /ask
# ---------------------------------------------------------------------------


@router.post(
    "/ask",
    response_model=AnswerResponse,
    summary="Ask a question",
)
def ask_question(
    body: QuestionRequest,
    rag_chain: RAGChain = Depends(get_rag_chain),
    store: SQLiteSessionStore = Depends(get_session_store),
) -> AnswerResponse:
    """Submit a natural-language question and receive an answer grounded in
    the ingested documents.

    If a ``session_id`` is provided the system keeps track of conversation
    history so follow-up questions can reference prior context.
    """
    chat_history = _load_history(store, body.session_id)

    try:
        result = rag_chain.ask(question=body.question, chat_history=chat_history)
    except Exception as exc:
        logger.exception("Error answering question")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {exc}",
        ) from exc

    _save_turn(store, body.session_id, body.question, result["answer"])

    return AnswerResponse(
        question=body.question,
        answer=result["answer"],
        sources=[SourceInfo(**s) for s in result.get("sources", [])],
    )


# ---------------------------------------------------------------------------
# POST /ask/stream
# ---------------------------------------------------------------------------


@router.post(
    "/ask/stream",
    summary="Ask a question and stream the answer",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"application/x-ndjson": {}},
            "description": (
                "Newline-delimited JSON events: one `sources` event, then "
                "`token` events, then `done` (or `error` if generation fails)."
            ),
        }
    },
)
def ask_question_stream(
    body: QuestionRequest,
    rag_chain: RAGChain = Depends(get_rag_chain),
    store: SQLiteSessionStore = Depends(get_session_store),
) -> StreamingResponse:
    """Same as ``POST /ask`` but the answer arrives token by token.

    Each line of the response body is one JSON event:

    - ``{"type": "sources", "sources": [...]}``
    - ``{"type": "token", "content": "..."}`` (repeated)
    - ``{"type": "done"}`` or ``{"type": "error", "detail": "..."}``

    The turn is saved to the session only if the answer completes.
    """
    chat_history = _load_history(store, body.session_id)

    def events() -> Iterator[str]:
        answer_parts: list[str] = []
        try:
            for event in rag_chain.stream(body.question, chat_history):
                if event["type"] == "token":
                    answer_parts.append(event["content"])
                yield json.dumps(event) + "\n"
        except Exception as exc:
            # Headers are already sent, so report the failure in-band.
            logger.exception("Error while streaming answer")
            yield (
                json.dumps({"type": "error", "detail": f"Failed to generate answer: {exc}"}) + "\n"
            )
            return

        _save_turn(store, body.session_id, body.question, "".join(answer_parts))
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# ---------------------------------------------------------------------------
# GET /documents
# ---------------------------------------------------------------------------


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed documents",
)
def list_documents(
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> DocumentListResponse:
    """Return a list of all documents currently stored in the vector store."""
    try:
        docs = rag_chain.list_documents()
    except Exception as exc:
        logger.exception("Failed to list documents")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not list documents: {exc}",
        ) from exc

    items = [
        DocumentInfo(
            name=d["source_id"],
            filename=Path(d.get("source") or d["source_id"]).name,
            chunk_count=d["chunk_count"],
        )
        for d in docs
    ]
    return DocumentListResponse(documents=items, total=len(items))


# ---------------------------------------------------------------------------
# DELETE /documents/{doc_name}
# ---------------------------------------------------------------------------


@router.delete(
    "/documents/{doc_name}",
    response_model=DeleteResponse,
    summary="Delete a document",
)
def delete_document(
    doc_name: str,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> DeleteResponse:
    """Remove a document (and all its chunks) from the vector store.

    *doc_name* is the ``name`` returned by ``GET /documents``.
    """
    try:
        success = rag_chain.delete_document(doc_name)
    except Exception as exc:
        logger.exception("Failed to delete document '%s'", doc_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Deletion failed: {exc}",
        ) from exc

    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_name}' not found.",
        )

    logger.info("Deleted document '%s'", doc_name)
    return DeleteResponse(
        message=f"Document '{doc_name}' deleted successfully.",
        success=True,
    )


# ---------------------------------------------------------------------------
# /sessions/{session_id}
# ---------------------------------------------------------------------------


@router.get(
    "/sessions/{session_id}",
    response_model=SessionHistoryResponse,
    summary="Get a session's conversation history",
)
def get_session(
    session_id: str,
    store: SQLiteSessionStore = Depends(get_session_store),
) -> SessionHistoryResponse:
    """Return every stored turn of *session_id*, oldest first.

    An unknown session simply has no messages.
    """
    messages = [
        ChatMessage(
            role="user" if isinstance(m, HumanMessage) else "assistant",
            content=m.content,
        )
        for m in store.get_history(session_id)
    ]
    return SessionHistoryResponse(session_id=session_id, messages=messages)


@router.delete(
    "/sessions/{session_id}",
    response_model=DeleteResponse,
    summary="Delete a session's conversation history",
)
def delete_session(
    session_id: str,
    store: SQLiteSessionStore = Depends(get_session_store),
) -> DeleteResponse:
    """Forget a conversation so the next question starts fresh."""
    if not store.delete_session(session_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return DeleteResponse(
        message=f"Session '{session_id}' deleted.",
        success=True,
    )
