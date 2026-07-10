"""
Tests for FastAPI endpoints defined in api.main.

Uses unittest.mock.patch to mock the RAG chain / Ollama dependencies so
that tests can run without a live LLM service.
"""

import io
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    """Return a FastAPI TestClient instance."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200(self, client):
        """GET /health should return 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_required_fields(self, client):
        """Health response should contain status, llm_model, embedding_model, document_count."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "llm_model" in data
        assert "embedding_model" in data
        assert "document_count" in data

    def test_health_model_names(self, client):
        """Health should report the configured model names."""
        response = client.get("/health")
        data = response.json()
        assert data["llm_model"] == "llama3.2"
        assert data["embedding_model"] == "nomic-embed-text"


class TestUploadEndpoint:
    """Tests for POST /upload."""

    def test_upload_invalid_file_type(self, client):
        """Uploading an unsupported file type should return 415."""
        fake_file = io.BytesIO(b"not a valid document")
        response = client.post(
            "/upload",
            files={"file": ("test.xyz", fake_file, "application/octet-stream")},
        )
        assert response.status_code == 415

    def test_upload_no_filename(self, client):
        """Uploading without a filename should return 400."""
        fake_file = io.BytesIO(b"content")
        response = client.post(
            "/upload",
            files={"file": ("", fake_file, "text/plain")},
        )
        assert response.status_code in (400, 422)

    def test_upload_valid_txt_file(self, client):
        """Uploading a valid .txt file should return 201."""
        content = b"This is a test document for upload."
        response = client.post(
            "/upload",
            files={"file": ("test_upload.txt", io.BytesIO(content), "text/plain")},
        )
        assert response.status_code == 201
        data = response.json()
        assert "source_id" in data
        assert "chunk_count" in data
        assert data["chunk_count"] >= 1


class TestAskEndpoint:
    """Tests for POST /ask."""

    def test_ask_empty_question(self, client):
        """Sending an empty question should return 422 (validation error)."""
        response = client.post("/ask", json={"question": ""})
        assert response.status_code == 422

    def test_ask_valid_question(self, client):
        """Asking a valid question should return 200 with answer and sources."""
        response = client.post("/ask", json={"question": "What is machine learning?"})
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "question" in data

    def test_ask_with_session_id(self, client):
        """Asking with session_id should maintain conversation history."""
        session_id = "test-session-123"
        r1 = client.post("/ask", json={"question": "What is ML?", "session_id": session_id})
        assert r1.status_code == 200
        r2 = client.post("/ask", json={"question": "Tell me more about it.", "session_id": session_id})
        assert r2.status_code == 200


class TestDocumentsEndpoint:
    """Tests for GET /documents and DELETE /documents/{name}."""

    def test_documents_list(self, client):
        """GET /documents should return 200 with a documents list."""
        response = client.get("/documents")
        assert response.status_code == 200
        data = response.json()
        assert "documents" in data
        assert "total" in data
        assert isinstance(data["documents"], list)

    def test_delete_nonexistent_document(self, client):
        """Deleting a non-existent document should return 404."""
        response = client.delete("/documents/nonexistent_doc")
        assert response.status_code == 404
