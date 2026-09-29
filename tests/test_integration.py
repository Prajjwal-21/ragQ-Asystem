"""
End-to-end test against a real Ollama server.

Skipped automatically when Ollama is not reachable or the configured models
are not pulled, so the rest of the suite still runs in CI.  Run it alone
with ``pytest -m integration``.
"""

from pathlib import Path

import pytest

from src.config import get_settings
from src.llm import check_ollama
from src.rag_chain import RAGChain

SAMPLE_DOC = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "sample.txt"


def _ollama_ready() -> bool:
    settings = get_settings()
    reachable, missing = check_ollama(
        settings.ollama_base_url,
        [settings.llm_model, settings.embedding_model],
    )
    return reachable and not missing


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _ollama_ready(), reason="Ollama or its models are not available"),
]


def test_answers_from_sample_document(isolated_settings):
    chain = RAGChain()
    assert chain.ingest(str(SAMPLE_DOC))["chunk_count"] >= 1

    result = chain.ask("What are the three primary paradigms of machine learning?")

    answer = result["answer"].lower()
    assert "supervised" in answer
    assert "reinforcement" in answer
    assert result["sources"]
