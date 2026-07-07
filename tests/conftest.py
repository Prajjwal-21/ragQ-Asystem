"""
Shared pytest fixtures for the RAG Q&A test suite.
"""

import os
import tempfile

import pytest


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
def tmp_text_file(sample_text_content: str, tmp_path):
    """Create a temporary .txt file populated with sample content."""
    file_path = tmp_path / "test_document.txt"
    file_path.write_text(sample_text_content, encoding="utf-8")
    return str(file_path)


@pytest.fixture
def tmp_pdf_dir(tmp_path):
    """Return a temporary directory path (for PDF-related tests)."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    return str(pdf_dir)
