"""
Tests for src.vectorstore.VectorStoreManager

Uses a temporary ChromaDB directory to avoid polluting the real store.
"""

import os
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from src.vectorstore import VectorStoreManager


@pytest.fixture
def vsm(tmp_chroma_dir, mock_embeddings):
    """Return a VectorStoreManager with a temp persist dir and mock embeddings."""
    with patch.dict(os.environ, {"CHROMA_PERSIST_DIR": tmp_chroma_dir, "COLLECTION_NAME": "test_collection"}):
        from src.config import get_settings
        get_settings.cache_clear()
        with patch("src.vectorstore.get_embedding_model", return_value=mock_embeddings):
            manager = VectorStoreManager()
            yield manager
        get_settings.cache_clear()


class TestVectorStoreManager:
    """Tests for VectorStoreManager CRUD operations."""

    def test_add_documents(self, vsm, sample_documents):
        """Adding documents should return the correct count."""
        count = vsm.add_documents(sample_documents, source_id="test_doc")
        assert count == 3

    def test_add_empty_documents(self, vsm):
        """Adding an empty list should return 0."""
        count = vsm.add_documents([], source_id="empty")
        assert count == 0

    def test_list_documents_empty(self, vsm):
        """Empty store should return an empty list."""
        docs = vsm.list_documents()
        assert docs == []

    def test_list_documents_after_add(self, vsm, sample_documents):
        """After adding documents, list should return them."""
        vsm.add_documents(sample_documents, source_id="test_doc")
        docs = vsm.list_documents()
        assert len(docs) >= 1
        source_ids = [d.get("source_id", d.get("name", "")) for d in docs]
        assert "test_doc" in source_ids

    def test_delete_document(self, vsm, sample_documents):
        """Deleting a document should remove its chunks."""
        vsm.add_documents(sample_documents, source_id="to_delete")
        assert vsm.delete_document("to_delete") is True
        docs = vsm.list_documents()
        assert all(d.get("source_id") != "to_delete" for d in docs)

    def test_delete_nonexistent_document(self, vsm):
        """Deleting a non-existent document should return False."""
        assert vsm.delete_document("no_such_doc") is False

    def test_get_retriever(self, vsm):
        """get_retriever should return a retriever object."""
        retriever = vsm.get_retriever(k=3)
        assert retriever is not None
        assert hasattr(retriever, "invoke")

    def test_get_all_documents_empty(self, vsm):
        """Empty store should return no documents."""
        docs = vsm.get_all_documents()
        assert docs == []

    def test_get_all_documents_after_add(self, vsm, sample_documents):
        """After adding, get_all_documents should return all chunks."""
        vsm.add_documents(sample_documents, source_id="all_docs_test")
        all_docs = vsm.get_all_documents()
        assert len(all_docs) == 3
