"""
Retriever factory for the RAG-Based Q&A System.

Constructs the appropriate LangChain retriever based on the application
settings — basic vector search, hybrid (BM25 + vector) search, and
optional cross-encoder re-ranking.
"""

import logging

from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever

from src.config import get_settings
from src.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)


class RetrieverFactory:
    """Builds and returns a LangChain retriever according to config flags.

    The factory supports three retrieval strategies that can be composed:

    1. **Basic** — pure vector similarity via ChromaDB.
    2. **Hybrid** — ensemble of BM25 (sparse) + vector (dense) retrievers.
    3. **Re-ranked** — wraps any base retriever with a cross-encoder
       re-ranker for improved precision.

    The :meth:`get_retriever` method inspects ``enable_hybrid_search``
    and ``enable_reranking`` from the settings and returns the appropriate
    combination automatically.

    Example::

        factory = RetrieverFactory(vectorstore_manager)
        retriever = factory.get_retriever()
    """

    # Default cross-encoder model for re-ranking.
    _RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, vectorstore_manager: VectorStoreManager) -> None:
        """Initialise the factory with a ``VectorStoreManager``.

        Args:
            vectorstore_manager: The manager that owns the underlying
                                 ChromaDB vector store.
        """
        self._manager = vectorstore_manager
        self._settings = get_settings()

    # ── individual retrievers ─────────────────────────────────────────────

    def get_basic_retriever(self, k: int | None = None):
        """Return a plain vector-similarity retriever.

        Args:
            k: Number of results.  Falls back to the ``retriever_k``
               setting when ``None``.

        Returns:
            A LangChain ``VectorStoreRetriever``.
        """
        return self._manager.get_retriever(k=k)

    def get_hybrid_retriever(self, k: int | None = None):
        """Return an ensemble retriever (BM25 + vector).

        The BM25 retriever operates over the full set of documents
        currently stored in the vector store.  Weights are set to
        0.4 (BM25) / 0.6 (vector) to favour semantic similarity while
        still benefiting from keyword matching.

        Args:
            k: Number of results per sub-retriever.  Falls back to the
               ``retriever_k`` setting when ``None``.

        Returns:
            An ``EnsembleRetriever``, or falls back to the basic
            retriever when the vector store is empty (BM25 cannot be
            initialised without documents).
        """
        search_k = k if k is not None else self._settings.retriever_k

        # BM25 needs documents up-front.
        all_docs = self._manager.get_all_documents()
        if not all_docs:
            logger.warning(
                "Vector store is empty — falling back to basic retriever"
            )
            return self.get_basic_retriever(k=search_k)

        bm25_retriever = BM25Retriever.from_documents(
            all_docs,
            k=search_k,
        )
        vector_retriever = self._manager.get_retriever(k=search_k)

        ensemble = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.4, 0.6],
        )
        logger.info(
            "Hybrid retriever created (BM25=0.4, vector=0.6, k=%d)",
            search_k,
        )
        return ensemble

    def get_reranked_retriever(
        self,
        base_retriever,
        top_n: int = 3,
    ):
        """Wrap *base_retriever* with a cross-encoder re-ranker.

        The re-ranker rescores the candidate documents retrieved by
        *base_retriever* and returns only the top-*n* most relevant ones.

        Args:
            base_retriever: Any LangChain retriever to wrap.
            top_n: Number of documents to keep after re-ranking.

        Returns:
            A ``ContextualCompressionRetriever`` that re-ranks results.
        """
        cross_encoder = HuggingFaceCrossEncoder(
            model_name=self._RERANKER_MODEL,
        )
        compressor = CrossEncoderReranker(
            model=cross_encoder,
            top_n=top_n,
        )
        reranked = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever,
        )
        logger.info(
            "Re-ranked retriever created (model=%s, top_n=%d)",
            self._RERANKER_MODEL,
            top_n,
        )
        return reranked

    # ── factory method ────────────────────────────────────────────────────

    def get_retriever(self):
        """Return the best retriever based on the current configuration.

        Inspects ``enable_hybrid_search`` and ``enable_reranking`` flags
        from the application settings and composes the retriever pipeline
        accordingly:

        - Hybrid search disabled, re-ranking disabled → basic retriever.
        - Hybrid search enabled → hybrid (BM25 + vector) retriever.
        - Re-ranking enabled → wraps whatever base retriever was chosen.

        Returns:
            A LangChain-compatible retriever instance.
        """
        if self._settings.enable_hybrid_search:
            logger.info("Using hybrid retriever")
            retriever = self.get_hybrid_retriever()
        else:
            logger.info("Using basic vector retriever")
            retriever = self.get_basic_retriever()

        if self._settings.enable_reranking:
            logger.info("Applying cross-encoder re-ranking")
            retriever = self.get_reranked_retriever(retriever)

        return retriever
