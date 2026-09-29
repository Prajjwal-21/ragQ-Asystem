"""
Tests for src.rag_chain.RAGChain
"""

from unittest.mock import patch

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from src.rag_chain import RAGChain
from tests.conftest import FAKE_ANSWER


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


class TestPipeline:
    """End-to-end tests of ingest → retrieve → generate with fake models."""

    def test_ingest_then_ask(self, rag_chain, tmp_text_file):
        """An ingested document should be retrieved and cited in the answer."""
        result = rag_chain.ingest(tmp_text_file)
        assert result["chunk_count"] >= 1

        answer = rag_chain.ask("What is deep learning?")
        assert answer["answer"] == FAKE_ANSWER
        assert answer["sources"], "expected retrieved chunks to be cited"
        assert all(s["document"] == tmp_text_file for s in answer["sources"])

    def test_reingest_replaces_chunks(self, rag_chain, tmp_text_file):
        """Ingesting the same file twice must not duplicate its chunks."""
        first = rag_chain.ingest(tmp_text_file)
        rag_chain.ingest(tmp_text_file)
        docs = rag_chain.list_documents()
        assert len(docs) == 1
        assert docs[0]["chunk_count"] == first["chunk_count"]

    def test_delete_document(self, rag_chain, tmp_text_file):
        """Deleted documents disappear from the listing."""
        source_id = rag_chain.ingest(tmp_text_file)["source_id"]
        assert rag_chain.delete_document(source_id) is True
        assert rag_chain.list_documents() == []
        assert rag_chain.delete_document(source_id) is False

    def test_ask_with_history(self, rag_chain, tmp_text_file):
        """Follow-up questions go through the history-aware retriever."""
        rag_chain.ingest(tmp_text_file)
        history = [HumanMessage(content="What is ML?"), AIMessage(content="A field of AI.")]
        with patch.object(
            rag_chain,
            "_build_history_aware_retriever",
            wraps=rag_chain._build_history_aware_retriever,
        ) as wrapped:
            result = rag_chain.ask("Tell me more", chat_history=history)
        wrapped.assert_called_once()
        assert result["answer"] == FAKE_ANSWER

    def test_errors_propagate(self, isolated_settings, tmp_text_file):
        """LLM failures must raise instead of returning a fake answer."""

        def broken_llm(_):
            raise ConnectionError("Ollama is down")

        chain = RAGChain(
            llm=RunnableLambda(broken_llm),
            embeddings=DeterministicFakeEmbedding(size=64),
        )
        chain.ingest(tmp_text_file)
        with pytest.raises(ConnectionError):
            chain.ask("What is deep learning?")

    def test_stream_yields_sources_then_tokens(self, rag_chain, tmp_text_file):
        """Streaming emits one sources event, then tokens forming the answer."""
        rag_chain.ingest(tmp_text_file)
        events = list(rag_chain.stream("What is deep learning?"))

        assert events[0]["type"] == "sources"
        assert events[0]["sources"]
        tokens = [e["content"] for e in events[1:]]
        assert all(e["type"] == "token" for e in events[1:])
        assert len(tokens) > 1, "answer should arrive in several chunks"
        assert "".join(tokens) == FAKE_ANSWER


class TestRetrieverCache:
    """The retriever is expensive to build and must be reused."""

    def test_retriever_reused_between_questions(self, rag_chain, tmp_text_file):
        rag_chain.ingest(tmp_text_file)
        with patch.object(
            rag_chain._retriever_factory,
            "get_retriever",
            wraps=rag_chain._retriever_factory.get_retriever,
        ) as build:
            rag_chain.ask("first question")
            rag_chain.ask("second question")
        assert build.call_count == 1

    def test_retriever_rebuilt_after_ingest(self, rag_chain, tmp_text_file):
        with patch.object(
            rag_chain._retriever_factory,
            "get_retriever",
            wraps=rag_chain._retriever_factory.get_retriever,
        ) as build:
            rag_chain.ask("before any documents")
            rag_chain.ingest(tmp_text_file)
            rag_chain.ask("after ingesting")
        assert build.call_count == 2
