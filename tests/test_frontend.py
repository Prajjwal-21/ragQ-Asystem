"""
Tests for the Streamlit frontend, run headless with Streamlit's AppTest.

HTTP calls to the API are mocked, so neither the API nor Ollama is needed.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")


def _json_response(payload: dict) -> MagicMock:
    resp = MagicMock(ok=True, status_code=200)
    resp.json.return_value = payload
    return resp


def _stream_response(lines: list[bytes]) -> MagicMock:
    resp = MagicMock(ok=True, status_code=200)
    resp.iter_lines.return_value = lines
    resp.__enter__.return_value = resp
    return resp


HEALTH = {
    "status": "ok",
    "llm_model": "llama3.2",
    "embedding_model": "nomic-embed-text",
    "document_count": 1,
    "ollama_reachable": True,
    "missing_models": [],
}
DOCUMENTS = {
    "documents": [{"name": "notes_1a2b3c4d", "filename": "notes.txt", "chunk_count": 3}],
    "total": 1,
}


def _fake_get(url, **_):
    return _json_response(HEALTH if url.endswith("/health") else DOCUMENTS)


@pytest.fixture
def app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=10)


def test_renders_when_api_is_down(app):
    with patch("requests.get", side_effect=requests.ConnectionError("refused")):
        app.run()
    assert not app.exception
    assert any("Could not reach the API" in c.value for c in app.caption)


def test_warns_about_missing_models(app):
    degraded = {**HEALTH, "status": "degraded", "missing_models": ["llama3.2"]}
    with patch(
        "requests.get",
        side_effect=lambda url, **_: _json_response(
            degraded if url.endswith("/health") else DOCUMENTS
        ),
    ):
        app.run()
    assert not app.exception
    assert any("ollama pull llama3.2" in w.value for w in app.warning)


def test_streams_answer_with_sources(app):
    stream = _stream_response(
        [
            b'{"type": "sources", "sources": [{"document": "data/uploads/notes.txt", '
            b'"page": 0, "content": "Deep learning uses neural networks."}]}',
            b'{"type": "token", "content": "Deep "}',
            b'{"type": "token", "content": "learning."}',
            b'{"type": "done"}',
        ]
    )
    with patch("requests.get", side_effect=_fake_get), patch("requests.post", return_value=stream):
        app.run()
        app.chat_input[0].set_value("What is deep learning?").run()

    assert not app.exception
    assistant = app.chat_message[-1]
    assert "Deep learning." in [m.value for m in assistant.markdown]
    # Page 0 from the API is shown to people as page 1.
    assert any("notes.txt** — page 1" in m.value for m in assistant.markdown)


def test_shows_streamed_error(app):
    stream = _stream_response([b'{"type": "error", "detail": "Ollama is down"}'])
    with patch("requests.get", side_effect=_fake_get), patch("requests.post", return_value=stream):
        app.run()
        app.chat_input[0].set_value("Q").run()

    assert not app.exception
    assert any("Ollama is down" in e.value for e in app.error)


def test_multi_paragraph_source_is_fully_quoted(app):
    stream = _stream_response(
        [
            b'{"type": "sources", "sources": [{"document": "notes.txt", "page": null, '
            b'"content": "Heading\\n\\nFirst paragraph."}]}',
            b'{"type": "done"}',
        ]
    )
    with patch("requests.get", side_effect=_fake_get), patch("requests.post", return_value=stream):
        app.run()
        app.chat_input[0].set_value("Q").run()

    assert not app.exception
    quotes = [m.value for m in app.chat_message[-1].markdown if m.value.startswith(">")]
    assert quotes == ["> Heading\n> \n> First paragraph.…"]
