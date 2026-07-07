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

    def test_health_endpoint(self, client):
        """GET /health should return 200 with status info."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data


class TestUploadEndpoint:
    """Tests for POST /upload."""

    def test_upload_invalid_file_type(self, client):
        """Uploading a file with an unsupported extension should return 400."""
        fake_file = io.BytesIO(b"not a valid document")
        response = client.post(
            "/upload",
            files={"file": ("test.xyz", fake_file, "application/octet-stream")},
        )
        assert response.status_code == 400


class TestAskEndpoint:
    """Tests for POST /ask."""

    def test_ask_empty_question(self, client):
        """Sending an empty question should return 422 (validation error)."""
        response = client.post("/ask", json={"question": ""})
        assert response.status_code == 422


class TestDocumentsEndpoint:
    """Tests for GET /documents."""

    def test_documents_list(self, client):
        """GET /documents should return 200 with a documents list."""
        response = client.get("/documents")
        assert response.status_code == 200
        data = response.json()
        assert "documents" in data
        assert isinstance(data["documents"], list)
