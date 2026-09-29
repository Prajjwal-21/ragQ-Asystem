"""
Tests for FastAPI endpoints defined in api.main.

The app runs against a real RAGChain with fake models (see the
``rag_chain`` fixture) and a temporary session store, injected through
``app.dependency_overrides``, so no Ollama server is needed.
"""

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_rag_chain, get_session_store
from api.main import app
from src.config import get_settings
from src.session_store import SQLiteSessionStore
from tests.conftest import FAKE_ANSWER


@pytest.fixture
def client(rag_chain):
    """Return a TestClient wired to the fake-model RAG chain."""
    store = SQLiteSessionStore(get_settings().session_db_path)
    app.dependency_overrides[get_rag_chain] = lambda: rag_chain
    app.dependency_overrides[get_session_store] = lambda: store
    with patch("api.main.initialize_rag_chain"), TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _upload(client, name="notes.txt", content=b"Deep learning uses neural networks."):
    return client.post("/upload", files={"file": (name, io.BytesIO(content), "text/plain")})


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_ok_when_ollama_ready(self, client):
        with patch("api.routes.check_ollama", return_value=(True, [])):
            data = client.get("/health").json()
        assert data["status"] == "ok"
        assert data["ollama_reachable"] is True
        assert data["llm_model"] == get_settings().llm_model
        assert data["document_count"] == 0

    def test_degraded_when_model_missing(self, client):
        with patch("api.routes.check_ollama", return_value=(True, ["llama3.2"])):
            response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "degraded"
        assert response.json()["missing_models"] == ["llama3.2"]

    def test_degraded_when_ollama_down(self, client):
        with patch("api.routes.check_ollama", return_value=(False, ["llama3.2"])):
            data = client.get("/health").json()
        assert data["status"] == "degraded"
        assert data["ollama_reachable"] is False


class TestUploadEndpoint:
    """Tests for POST /upload."""

    def test_upload_valid_txt_file(self, client):
        response = _upload(client)
        assert response.status_code == 201
        data = response.json()
        assert data["source_id"].startswith("notes_")
        assert data["chunk_count"] >= 1

    def test_upload_invalid_file_type(self, client):
        response = _upload(client, name="script.exe")
        assert response.status_code == 415

    def test_upload_no_filename(self, client):
        response = _upload(client, name="")
        assert response.status_code in (400, 422)

    def test_upload_too_large(self, client, monkeypatch):
        monkeypatch.setenv("MAX_FILE_SIZE_MB", "0")
        get_settings.cache_clear()
        response = _upload(client)
        assert response.status_code == 413

    def test_upload_path_traversal_is_contained(self, client, tmp_path):
        """A filename with ../ must be saved inside the upload directory."""
        response = _upload(client, name="../../escaped.txt")
        assert response.status_code == 201
        upload_dir = Path(get_settings().upload_dir)
        assert (upload_dir / "escaped.txt").exists()
        assert not (tmp_path.parent / "escaped.txt").exists()


class TestAskEndpoint:
    """Tests for POST /ask."""

    def test_ask_empty_question(self, client):
        response = client.post("/ask", json={"question": ""})
        assert response.status_code == 422

    def test_ask_returns_answer_and_sources(self, client):
        _upload(client)
        response = client.post("/ask", json={"question": "What is deep learning?"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == FAKE_ANSWER
        assert data["sources"]
        assert data["sources"][0]["document"].endswith("notes.txt")

    def test_ask_saves_session_history(self, client):
        session = {"session_id": "s1"}
        client.post("/ask", json={"question": "What is ML?", **session})
        client.post("/ask", json={"question": "Tell me more.", **session})

        history = client.get("/sessions/s1").json()["messages"]
        assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
        assert history[2]["content"] == "Tell me more."

    def test_ask_failure_returns_500_and_saves_nothing(self, client):
        broken = MagicMock()
        broken.ask.side_effect = ConnectionError("Ollama is down")
        app.dependency_overrides[get_rag_chain] = lambda: broken

        response = client.post("/ask", json={"question": "Q", "session_id": "s2"})
        assert response.status_code == 500
        assert "Ollama is down" in response.json()["detail"]
        assert client.get("/sessions/s2").json()["messages"] == []


class TestAskStreamEndpoint:
    """Tests for POST /ask/stream."""

    @staticmethod
    def _events(response) -> list[dict]:
        return [json.loads(line) for line in response.text.splitlines() if line]

    def test_stream_events(self, client):
        _upload(client)
        response = client.post("/ask/stream", json={"question": "What is deep learning?"})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/x-ndjson")

        events = self._events(response)
        assert events[0]["type"] == "sources"
        assert events[-1] == {"type": "done"}
        tokens = [e["content"] for e in events if e["type"] == "token"]
        assert "".join(tokens) == FAKE_ANSWER

    def test_stream_saves_full_answer_to_session(self, client):
        client.post("/ask/stream", json={"question": "Q", "session_id": "s3"})
        history = client.get("/sessions/s3").json()["messages"]
        assert history[1] == {"role": "assistant", "content": FAKE_ANSWER}

    def test_stream_reports_errors_in_band(self, client):
        broken = MagicMock()
        broken.stream.side_effect = ConnectionError("Ollama is down")
        app.dependency_overrides[get_rag_chain] = lambda: broken

        response = client.post("/ask/stream", json={"question": "Q", "session_id": "s4"})
        events = self._events(response)
        assert events[-1]["type"] == "error"
        assert "Ollama is down" in events[-1]["detail"]
        assert client.get("/sessions/s4").json()["messages"] == []


class TestDocumentsEndpoint:
    """Tests for GET /documents and DELETE /documents/{name}."""

    def test_list_and_delete(self, client):
        source_id = _upload(client).json()["source_id"]

        docs = client.get("/documents").json()
        assert docs["total"] == 1
        assert docs["documents"][0]["name"] == source_id
        assert docs["documents"][0]["filename"] == "notes.txt"

        assert client.delete(f"/documents/{source_id}").status_code == 200
        assert client.get("/documents").json()["total"] == 0

    def test_delete_nonexistent_document(self, client):
        response = client.delete("/documents/nonexistent_doc")
        assert response.status_code == 404


class TestSessionsEndpoint:
    """Tests for /sessions/{session_id}."""

    def test_unknown_session_is_empty(self, client):
        assert client.get("/sessions/nope").json()["messages"] == []

    def test_delete_session(self, client):
        client.post("/ask", json={"question": "Q", "session_id": "s5"})
        assert client.delete("/sessions/s5").status_code == 200
        assert client.get("/sessions/s5").json()["messages"] == []
        assert client.delete("/sessions/s5").status_code == 404
