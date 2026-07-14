"""
Tests for src.document_processor.DocumentProcessor
"""

import os
import tempfile

import pytest

from src.document_processor import DocumentProcessor


@pytest.fixture
def processor():
    """Return a DocumentProcessor instance with sensible test defaults."""
    return DocumentProcessor(chunk_size=200, chunk_overlap=50)


class TestDocumentProcessor:
    """Unit tests for DocumentProcessor."""

    def test_load_text_document(self, processor, tmp_text_file):
        """Loading a .txt file should return a non-empty list of Documents."""
        documents = processor.load_document(tmp_text_file)
        assert len(documents) > 0
        assert documents[0].page_content  # non-empty content

    def test_chunk_documents(self, processor, tmp_text_file):
        """Chunking should produce multiple chunks from a long document."""
        documents = processor.load_document(tmp_text_file)
        chunks = processor.chunk_documents(documents)
        # With a 200-char chunk size the sample text should split into several chunks
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.page_content  # each chunk has content

    def test_chunk_overlap(self, processor, tmp_text_file):
        """Consecutive chunks should share overlapping text."""
        documents = processor.load_document(tmp_text_file)
        chunks = processor.chunk_documents(documents)
        if len(chunks) >= 2:
            # Check that some text from the end of chunk N appears
            # at the start of chunk N+1 (overlap region)
            overlap_found = False
            for i in range(len(chunks) - 1):
                # Use a sliding window — check shorter substrings
                tail = chunks[i].page_content
                head = chunks[i + 1].page_content[:100]
                for window in range(20, 5, -1):
                    if tail[-window:] in head:
                        overlap_found = True
                        break
                if overlap_found:
                    break
            assert overlap_found, "Expected overlapping content between consecutive chunks"

    def test_process_pipeline(self, processor, tmp_text_file):
        """The full load → chunk pipeline should return ready-to-index chunks."""
        chunks = processor.process(tmp_text_file)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.page_content
            assert chunk.metadata.get("source") is not None

    def test_unsupported_format(self, processor, tmp_path):
        """Attempting to load an unsupported file format should raise an error."""
        bad_file = tmp_path / "bad_file.xyz"
        bad_file.write_text("some content")
        with pytest.raises((ValueError, Exception)):
            processor.load_document(str(bad_file))
