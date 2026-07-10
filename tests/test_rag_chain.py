"""
Tests for src.rag_chain.RAGChain
"""

import pytest
from langchain_core.documents import Document

from src.rag_chain import RAGChain


class TestMakeSourceId:
    """Tests for RAGChain._make_source_id static method."""

    def test_deterministic(self):
        """Same path should always produce the same source_id."""
        id1 = RAGChain._make_source_id("/tmp/test.pdf")
        id2 = RAGChain._make_source_id("/tmp/test.pdf")
        assert id1 == id2

    def test_contains_filename_stem(self):
        """Source ID should contain the original filename stem."""
        source_id = RAGChain._make_source_id("/some/path/report.pdf")
        assert "report" in source_id

    def test_different_paths_different_ids(self):
        """Different file paths should produce different source IDs."""
        id1 = RAGChain._make_source_id("/path/a/doc.txt")
        id2 = RAGChain._make_source_id("/path/b/doc.txt")
        assert id1 != id2


class TestExtractSources:
    """Tests for RAGChain._extract_sources static method."""

    def test_extract_basic(self):
        """Should extract source info from document metadata."""
        docs = [
            Document(page_content="content 1", metadata={"source": "doc.txt", "page": 0}),
            Document(page_content="content 2", metadata={"source": "doc.txt", "page": 1}),
        ]
        sources = RAGChain._extract_sources(docs)
        assert len(sources) == 2
        assert sources[0]["document"] == "doc.txt"
        assert sources[0]["page"] == 0

    def test_deduplication(self):
        """Duplicate documents should be deduplicated."""
        docs = [
            Document(page_content="same content", metadata={"source": "doc.txt", "page": 0}),
            Document(page_content="same content", metadata={"source": "doc.txt", "page": 0}),
        ]
        sources = RAGChain._extract_sources(docs)
        assert len(sources) == 1

    def test_empty_input(self):
        """Empty input should return empty list."""
        sources = RAGChain._extract_sources([])
        assert sources == []

    def test_missing_metadata(self):
        """Documents with missing metadata should use defaults."""
        docs = [Document(page_content="content", metadata={})]
        sources = RAGChain._extract_sources(docs)
        assert len(sources) == 1
        assert sources[0]["document"] == "unknown"
        assert sources[0]["page"] is None

    def test_page_cast_to_int(self):
        """String page numbers should be cast to int."""
        docs = [Document(page_content="content", metadata={"source": "doc.txt", "page": "5"})]
        sources = RAGChain._extract_sources(docs)
        assert sources[0]["page"] == 5
