"""
Shared pytest fixtures for the RAG Q&A test suite.

Provides mock components that avoid hitting Ollama / ChromaDB
so tests can run in CI without external services.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document


@pytest.fixture
def sample_text_content() -> str:
    """Return a representative sample text string for testing."""
    return (
        "Machine learning is a subset of artificial intelligence that focuses on "
        "building systems that learn from data. Unlike traditional programming where "
        "rules are explicitly coded, machine learning algorithms identify patterns in "
        "data and make decisions with minimal human intervention.\n\n"
        "Deep learning, a further subset of machine learning, uses neural networks "
        "with many layers to model complex patterns in large amounts of data. "
        "Applications include image recognition, natural language processing, and "
        "autonomous vehicles.\n\n"
        "Reinforcement learning is another paradigm where an agent learns to make "
        "decisions by interacting with an environment and receiving rewards or "
        "penalties. This approach has been successfully applied to game playing, "
        "robotics, and resource management."
    )


@pytest.fixture
def tmp_text_file(sample_text_content: str, tmp_path) -> str:
    """Create a temporary .txt file populated with sample content."""
    file_path = tmp_path / "test_document.txt"
    file_path.write_text(sample_text_content, encoding="utf-8")
    return str(file_path)


@pytest.fixture
def tmp_pdf_dir(tmp_path) -> str:
    """Return a temporary directory path (for PDF-related tests)."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    return str(pdf_dir)


@pytest.fixture
def sample_documents() -> list[Document]:
    """Return a list of sample LangChain Document objects."""
    return [
        Document(
            page_content="Machine learning is a branch of artificial intelligence.",
            metadata={"source": "doc1.txt", "page": 0},
        ),
        Document(
            page_content="Deep learning uses neural networks with many layers.",
            metadata={"source": "doc1.txt", "page": 1},
        ),
        Document(
            page_content="Reinforcement learning involves rewards and penalties.",
            metadata={"source": "doc2.txt", "page": 0},
        ),
    ]


@pytest.fixture
def mock_embeddings():
    """Return a mock embedding model that returns fixed-length vectors."""
    mock = MagicMock()
    mock.embed_documents.return_value = [[0.1] * 768 for _ in range(10)]
    mock.embed_query.return_value = [0.1] * 768
    return mock


@pytest.fixture
def mock_llm():
    """Return a mock LLM that returns a canned response."""
    mock = MagicMock()
    mock.invoke.return_value = MagicMock(content="This is a test answer.")
    return mock


@pytest.fixture
def tmp_chroma_dir(tmp_path) -> str:
    """Return a temporary directory for ChromaDB persistence."""
    chroma_dir = tmp_path / "chroma_test"
    chroma_dir.mkdir()
    return str(chroma_dir)
