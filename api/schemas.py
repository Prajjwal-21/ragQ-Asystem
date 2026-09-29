"""Pydantic models for API request/response validation."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """Request body for the /ask and /ask/stream endpoints."""

    question: str = Field(..., min_length=1, description="The question to ask")
    session_id: str | None = Field(default=None, description="Session ID for conversation memory")


class SourceInfo(BaseModel):
    """A single source reference returned alongside an answer."""

    document: str
    page: int | None = None
    content: str


class AnswerResponse(BaseModel):
    """Response body for the /ask endpoint."""

    question: str
    answer: str
    sources: list[SourceInfo] = []
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DocumentInfo(BaseModel):
    """Metadata for a single indexed document."""

    name: str = Field(description="Document ID; use it to delete the document")
    filename: str = Field(description="Original file name")
    chunk_count: int


class DocumentListResponse(BaseModel):
    """Response body for the GET /documents endpoint."""

    documents: list[DocumentInfo]
    total: int


class UploadResponse(BaseModel):
    """Response body for the POST /upload endpoint."""

    message: str
    source_id: str
    chunk_count: int


class DeleteResponse(BaseModel):
    """Response body for DELETE endpoints."""

    message: str
    success: bool


class ChatMessage(BaseModel):
    """One turn of a stored conversation."""

    role: Literal["user", "assistant"]
    content: str


class SessionHistoryResponse(BaseModel):
    """Response body for the GET /sessions/{session_id} endpoint."""

    session_id: str
    messages: list[ChatMessage]


class HealthResponse(BaseModel):
    """Response body for the GET /health endpoint."""

    status: Literal["ok", "degraded"] = Field(
        description="'degraded' when Ollama is unreachable or a model is missing"
    )
    llm_model: str
    embedding_model: str
    document_count: int
    ollama_reachable: bool
    missing_models: list[str] = []
