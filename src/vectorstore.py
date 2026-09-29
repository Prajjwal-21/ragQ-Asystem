"""
Vector store management module for the RAG-Based Q&A System.

Wraps ChromaDB (via ``langchain_chroma``) with persistent storage and
provides high-level operations for adding, deleting, listing, and
retrieving documents.
"""

import logging
from collections import defaultdict

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import get_settings
from src.embeddings import get_embedding_model

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages a persistent ChromaDB-backed vector store.

    All documents are stored in a single Chroma collection whose name
    and persistence directory come from the application ``Settings``.

    Example::

        manager = VectorStoreManager()
        count = manager.add_documents(chunks, source_id="paper.pdf")
        retriever = manager.get_retriever(k=5)
    """

    def __init__(self, embeddings: Embeddings | None = None) -> None:
        """Initialise the Chroma vector store with persistent storage.

        Args:
            embeddings: Embedding model to use.  Defaults to the Ollama model
                        from the settings; tests inject a fake one.
        """
        settings = get_settings()
        self._persist_dir: str = settings.chroma_persist_dir
        self._collection_name: str = settings.collection_name
        self._retriever_k: int = settings.retriever_k

        # Create a persistent ChromaDB client.
        self._client = chromadb.PersistentClient(path=self._persist_dir)

        # Build the LangChain Chroma wrapper on top of the client.
        self._embeddings = embeddings or get_embedding_model()
        self._vectorstore = Chroma(
            client=self._client,
            collection_name=self._collection_name,
            embedding_function=self._embeddings,
        )
        logger.info(
            "VectorStoreManager initialised (collection=%s, persist_dir=%s)",
            self._collection_name,
            self._persist_dir,
        )

    # ── public API ────────────────────────────────────────────────────────

    def add_documents(
        self,
        documents: list[Document],
        source_id: str,
    ) -> int:
        """Add document chunks to the vector store.

        Each chunk receives a ``source_id`` metadata field so it can later
        be deleted or filtered by source.

        Args:
            documents: Pre-chunked ``Document`` objects to embed and store.
            source_id: Logical identifier for the parent document
                       (e.g. the original filename).

        Returns:
            The number of chunks that were added.
        """
        if not documents:
            logger.warning("add_documents called with an empty list")
            return 0

        # Stamp every chunk with the source_id.
        for doc in documents:
            doc.metadata["source_id"] = source_id

        self._vectorstore.add_documents(documents)
        logger.info(
            "Added %d chunk(s) for source_id='%s'",
            len(documents),
            source_id,
        )
        return len(documents)

    def delete_document(self, source_id: str) -> bool:
        """Remove all chunks that belong to *source_id*.

        Args:
            source_id: The identifier previously passed to
                       :meth:`add_documents`.

        Returns:
            ``True`` if at least one chunk was deleted, ``False`` otherwise.
        """
        collection = self._client.get_or_create_collection(
            name=self._collection_name,
        )

        # Fetch IDs whose metadata matches the source_id.
        results = collection.get(where={"source_id": source_id})
        ids_to_delete: list[str] = results.get("ids", [])

        if not ids_to_delete:
            logger.warning(
                "No chunks found for source_id='%s'; nothing to delete",
                source_id,
            )
            return False

        collection.delete(ids=ids_to_delete)
        logger.info(
            "Deleted %d chunk(s) for source_id='%s'",
            len(ids_to_delete),
            source_id,
        )
        return True

    def list_documents(self) -> list[dict]:
        """Return a summary of all unique documents in the store.

        Returns:
            A list of dicts, each containing:

            - ``source_id`` – the logical document identifier
            - ``source`` – the original file path (if available)
            - ``chunk_count`` – how many chunks belong to this document
        """
        collection = self._client.get_or_create_collection(
            name=self._collection_name,
        )
        results = collection.get(include=["metadatas"])
        metadatas: list[dict] = results.get("metadatas", [])

        # Aggregate by source_id.
        source_map: dict[str, dict] = defaultdict(
            lambda: {"source_id": "", "source": "", "chunk_count": 0},
        )
        for meta in metadatas:
            sid = meta.get("source_id", "unknown")
            source_map[sid]["source_id"] = sid
            source_map[sid]["source"] = meta.get("source", "")
            source_map[sid]["chunk_count"] += 1

        documents = list(source_map.values())
        logger.info("Listed %d unique document(s)", len(documents))
        return documents

    def get_retriever(self, k: int | None = None):
        """Return a LangChain retriever backed by the vector store.

        Args:
            k: Number of results to retrieve.  Falls back to the
               ``retriever_k`` setting when ``None``.

        Returns:
            A LangChain ``VectorStoreRetriever``.
        """
        search_k = k if k is not None else self._retriever_k
        return self._vectorstore.as_retriever(
            search_kwargs={"k": search_k},
        )

    def get_all_documents(self) -> list[Document]:
        """Return every document stored in the collection.

        This is primarily needed by the BM25 retriever, which operates
        over raw text rather than embeddings.

        Returns:
            A list of ``Document`` objects with metadata.  Returns an
            empty list when the collection is empty.
        """
        collection = self._client.get_or_create_collection(
            name=self._collection_name,
        )
        results = collection.get(include=["documents", "metadatas"])

        documents: list[Document] = []
        raw_docs = results.get("documents", [])
        raw_metas = results.get("metadatas", [])

        for text, meta in zip(raw_docs, raw_metas, strict=True):
            documents.append(Document(page_content=text, metadata=meta or {}))

        logger.info("Retrieved %d document(s) from the collection", len(documents))
        return documents

    @property
    def vectorstore(self) -> Chroma:
        """Direct access to the underlying ``Chroma`` instance."""
        return self._vectorstore
