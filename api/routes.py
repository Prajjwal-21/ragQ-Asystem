"""FastAPI route definitions for the RAG Q&A system.

Endpoints
---------
GET  /health              – System health check
POST /upload              – Upload and ingest a document
POST /ask                 – Ask a question
GET  /documents           – List indexed documents
DELETE /documents/{name}  – Remove a document by name
"""

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from langchain_core.messages import AIMessage, HumanMessage

from api.dependencies import get_rag_chain
from api.schemas import (
    AnswerResponse,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    QuestionRequest,
    SourceInfo,
    UploadResponse,
)
from src.config import get_settings
from src.rag_chain import RAGChain
from src.session_store import SQLiteSessionStore

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Persistent conversation session store (SQLite-backed)
# ---------------------------------------------------------------------------
_session_store: SQLiteSessionStore | None = None


def _get_session_store() -> SQLiteSessionStore:
    """Lazy-initialize the session store singleton."""
    global _session_store
    if _session_store is None:
        settings = get_settings()
        _session_store = SQLiteSessionStore(settings.session_db_path)
    return _session_store


# Allowed upload extensions
_ALLOWED_EXTENSIONS: set[str] = {".pdf", ".txt", ".md"}


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _get_or_create_session(session_id: str | None) -> tuple[str | None, list]:
    """Return ``(session_id, history)`` for an optional session id.

    If *session_id* is ``None`` the caller does not want history tracking and
    an empty list is returned.  Otherwise the existing history for the id is
    loaded from the persistent session store.
    """
    if session_id is None:
        return None, []
    store = _get_session_store()
    history = store.get_history(session_id)
    return session_id, history


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
)
async def health_check(
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> HealthResponse:
    """Return current system health information.

    Reports the loaded LLM / embedding models and the number of indexed
    documents so operators can verify the service is running correctly.
    """
    try:
        settings = get_settings()
        documents = rag_chain._vectorstore_manager.list_documents()
        return HealthResponse(
            status="healthy",
            llm_model=settings.llm_model,
            embedding_model=settings.embedding_model,
            document_count=len(documents),
        )
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service unhealthy: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# POST /upload
# ---------------------------------------------------------------------------

@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a document",
)
async def upload_document(
    file: UploadFile,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> UploadResponse:
    """Accept a file upload, persist it to disk, and ingest it into the
    vector store.

    Supported file types: ``.pdf``, ``.txt``, ``.md``.
    """
    # --- Validate filename / extension ------------------------------------
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file has no filename.",
        )

    suffix = Path(file.filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Allowed types: {', '.join(sorted(_ALLOWED_EXTENSIONS))}"
            ),
        )

    # --- Validate file size -----------------------------------------------
    settings = get_settings()
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    contents = await file.read()
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size ({len(contents) / (1024 * 1024):.1f} MB) exceeds "
                f"the {settings.max_file_size_mb} MB limit."
            ),
        )

    # --- Persist to the upload directory ----------------------------------
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / file.filename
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
        file.filename,
        result["source_id"],
        result["chunk_count"],
    )
    return UploadResponse(
        message=f"Successfully ingested '{file.filename}'",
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
async def ask_question(
    body: QuestionRequest,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> AnswerResponse:
    """Submit a natural-language question and receive an answer grounded in
    the ingested documents.

    If a ``session_id`` is provided the system keeps track of conversation
    history so follow-up questions can reference prior context.
    """
    session_id, chat_history = _get_or_create_session(body.session_id)

    try:
        result = rag_chain.ask(
            question=body.question,
            chat_history=chat_history if chat_history else None,
        )
    except Exception as exc:
        logger.exception("Error answering question")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {exc}",
        ) from exc

    # --- Update session history -------------------------------------------
    if session_id is not None:
        store = _get_session_store()
        store.append(session_id, HumanMessage(content=body.question))
        store.append(session_id, AIMessage(content=result["answer"]))

    sources = [
        SourceInfo(
            document=s.get("document", ""),
            page=s.get("page"),
            content=s.get("content", ""),
        )
        for s in result.get("sources", [])
    ]

    return AnswerResponse(
        question=body.question,
        answer=result["answer"],
        sources=sources,
    )


# ---------------------------------------------------------------------------
# GET /documents
# ---------------------------------------------------------------------------

@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed documents",
)
async def list_documents(
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> DocumentListResponse:
    """Return a list of all documents currently stored in the vector store."""
    try:
        docs = rag_chain._vectorstore_manager.list_documents()
    except Exception as exc:
        logger.exception("Failed to list documents")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not list documents: {exc}",
        ) from exc

    items = [
        DocumentInfo(name=d.get("source_id", d.get("name", "unknown")), chunk_count=d["chunk_count"])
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
async def delete_document(
    doc_name: str,
    rag_chain: RAGChain = Depends(get_rag_chain),
) -> DeleteResponse:
    """Remove a document (and all its chunks) from the vector store by name."""
    try:
        success = rag_chain._vectorstore_manager.delete_document(doc_name)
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
