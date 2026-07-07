"""Pydantic models for API request/response validation."""

from datetime import datetime

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """Request body for the /ask endpoint."""

    question: str = Field(..., min_length=1, description="The question to ask")
    session_id: str | None = Field(
        default=None, description="Session ID for conversation memory"
    )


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
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class DocumentInfo(BaseModel):
    """Metadata for a single indexed document."""

    name: str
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
    """Response body for the DELETE /documents/{doc_name} endpoint."""

    message: str
    success: bool


class HealthResponse(BaseModel):
    """Response body for the GET /health endpoint."""

    status: str
    llm_model: str
    embedding_model: str
    document_count: int
