"""
Tests for src.retriever.RetrieverFactory
"""

import os
from unittest.mock import MagicMock, patch

import pytest
from langchain_community.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.retriever import RetrieverFactory


@pytest.fixture
def mock_vsm():
    """Return a mock VectorStoreManager."""
    mock = MagicMock()
    mock.get_retriever.return_value = MagicMock(spec=BaseRetriever)
    mock.get_all_documents.return_value = [
        Document(page_content="Test document 1", metadata={}),
        Document(page_content="Test document 2", metadata={}),
    ]
    return mock


@pytest.fixture
def factory(mock_vsm):
    """Return a RetrieverFactory with a mocked VectorStoreManager."""
    with patch.dict(os.environ, {"ENABLE_HYBRID_SEARCH": "false", "ENABLE_RERANKING": "false"}):
        from src.config import get_settings

        get_settings.cache_clear()
        f = RetrieverFactory(mock_vsm)
        yield f
        get_settings.cache_clear()


class TestRetrieverFactory:
    """Tests for RetrieverFactory."""

    def test_get_basic_retriever(self, factory, mock_vsm):
        """Basic retriever should delegate to vectorstore.get_retriever."""
        retriever = factory.get_basic_retriever(k=5)
        mock_vsm.get_retriever.assert_called_with(k=5)
        assert retriever is not None

    def test_get_hybrid_retriever(self, factory, mock_vsm):
        """Hybrid retriever should combine BM25 and vector retrievers."""
        retriever = factory.get_hybrid_retriever(k=3)
        assert retriever is not None
        mock_vsm.get_all_documents.assert_called()

    def test_hybrid_fallback_on_empty_store(self, factory, mock_vsm):
        """Hybrid retriever should fall back to basic when store is empty."""
        mock_vsm.get_all_documents.return_value = []
        factory.get_hybrid_retriever(k=3)
        mock_vsm.get_retriever.assert_called()

    def test_get_retriever_basic_by_default(self, factory):
        """Default config (no hybrid, no reranking) should return basic."""
        retriever = factory.get_retriever()
        assert retriever is not None

    def test_get_retriever_hybrid_when_enabled(self, mock_vsm):
        """When hybrid is enabled, get_retriever should return hybrid."""
        with patch.dict(os.environ, {"ENABLE_HYBRID_SEARCH": "true", "ENABLE_RERANKING": "false"}):
            from src.config import get_settings

            get_settings.cache_clear()
            f = RetrieverFactory(mock_vsm)
            f.get_retriever()
            mock_vsm.get_all_documents.assert_called()
            get_settings.cache_clear()

    def test_cross_encoder_loaded_once(self, factory):
        """The re-ranking model is loaded once and reused across retrievers."""
        fake_encoder = MagicMock(spec=BaseCrossEncoder)
        with patch("src.retriever.HuggingFaceCrossEncoder", return_value=fake_encoder) as load:
            factory.get_reranked_retriever(factory.get_basic_retriever())
            factory.get_reranked_retriever(factory.get_basic_retriever())
        load.assert_called_once()


def test_hybrid_returns_at_most_k_documents(mock_vsm):
    """BM25 and vector search find different chunks; the fused result keeps only k."""
    # BM25 matches the first three (keyword overlap); the stand-in vector
    # retriever returns the last three, so the ensemble's union has six.
    docs = [Document(page_content=f"gradient descent step {i}") for i in range(3)] + [
        Document(page_content=f"unrelated filler text {i}") for i in range(5)
    ]

    class LastDocs(BaseRetriever):
        def _get_relevant_documents(self, query, *, run_manager):
            return docs[-3:]

    mock_vsm.get_all_documents.return_value = docs
    mock_vsm.get_retriever.return_value = LastDocs()
    with patch.dict(os.environ, {"ENABLE_HYBRID_SEARCH": "true", "ENABLE_RERANKING": "false"}):
        from src.config import get_settings

        get_settings.cache_clear()
        retriever = RetrieverFactory(mock_vsm).get_hybrid_retriever(k=3)
        get_settings.cache_clear()

    assert len(retriever.invoke("gradient descent")) == 3
