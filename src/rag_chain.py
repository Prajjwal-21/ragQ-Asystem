"""
RAG chain orchestration module for the RAG-Based Q&A System.

Ties together document processing, vector storage, retrieval, and LLM
generation into a single, easy-to-use ``RAGChain`` class that supports
both one-shot Q&A and multi-turn conversational retrieval.
"""

import hashlib
import logging
import threading
from collections.abc import Iterator
from pathlib import Path

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import (
    create_history_aware_retriever,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.config import get_settings
from src.document_processor import DocumentProcessor
from src.llm import get_llm
from src.retriever import RetrieverFactory
from src.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)

# ── Prompt templates ──────────────────────────────────────────────────────

_CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given the chat history and the latest user question, which might "
    "reference context from the chat history, formulate a standalone "
    "question that can be understood without the chat history. "
    "Do NOT answer the question — just reformulate it if needed, "
    "otherwise return it as-is."
)

_QA_SYSTEM_PROMPT = (
    "You are a helpful assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the user's "
    "question. If you don't know the answer or the context doesn't "
    "contain enough information, say that you don't know — do not "
    "make up an answer.\n\n"
    "Context:\n{context}"
)


class RAGChain:
    """End-to-end RAG pipeline: ingest documents and answer questions.

    Orchestrates :class:`DocumentProcessor`, :class:`VectorStoreManager`,
    :class:`RetrieverFactory`, and a ``ChatOllama`` LLM into a coherent
    retrieval-augmented generation chain with optional conversation
    memory.

    The LLM and embedding model default to the Ollama models from the
    settings but can be injected, which lets the whole pipeline run in
    tests with fake models.

    Example::

        rag = RAGChain()
        rag.ingest("data/uploads/paper.pdf")
        result = rag.ask("What is the main contribution?")
        print(result["answer"])
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        """Initialise all pipeline components.

        Args:
            llm: Chat model for answering.  Defaults to ``get_llm()``.
            embeddings: Embedding model.  Defaults to the Ollama model.
        """
        self._settings = get_settings()
        self._processor = DocumentProcessor()
        self._vectorstore_manager = VectorStoreManager(embeddings=embeddings)
        self._retriever_factory = RetrieverFactory(self._vectorstore_manager)
        self._llm = llm or get_llm()

        # Building a hybrid retriever indexes every chunk with BM25, so the
        # retriever is cached and only rebuilt when the document set changes.
        self._retriever = None
        self._retriever_lock = threading.Lock()

        logger.info("RAGChain initialised")

    # ── ingestion ─────────────────────────────────────────────────────────

    def ingest(self, file_path: str) -> dict:
        """Process and index a document into the vector store.

        The file is loaded, chunked, and embedded.  A deterministic
        ``source_id`` is derived from the filename so that re-ingestion
        of the same file replaces the old chunks.

        Args:
            file_path: Path to the document file.

        Returns:
            A dict with keys:

            - ``source_id`` – the identifier used in the vector store.
            - ``chunk_count`` – number of chunks that were indexed.

        Raises:
            FileNotFoundError: If *file_path* does not exist.
            ValueError: If the file type is unsupported.
        """
        source_id = self._make_source_id(file_path)
        logger.info("Ingesting '%s' as source_id='%s'", file_path, source_id)

        # Remove previous version if it exists.
        self._vectorstore_manager.delete_document(source_id)

        # Process and store.
        chunks = self._processor.process(file_path)
        if not chunks:
            logger.warning("No chunks produced for '%s'", file_path)
            self._invalidate_retriever()
            return {"source_id": source_id, "chunk_count": 0}

        count = self._vectorstore_manager.add_documents(chunks, source_id)
        self._invalidate_retriever()
        logger.info("Ingested %d chunk(s) for '%s'", count, file_path)
        return {"source_id": source_id, "chunk_count": count}

    # ── document management ───────────────────────────────────────────────

    def list_documents(self) -> list[dict]:
        """Return a summary of every indexed document.

        See :meth:`VectorStoreManager.list_documents` for the dict keys.
        """
        return self._vectorstore_manager.list_documents()

    def delete_document(self, source_id: str) -> bool:
        """Remove all chunks of *source_id* from the index.

        Returns:
            ``True`` if the document existed and was deleted.
        """
        deleted = self._vectorstore_manager.delete_document(source_id)
        if deleted:
            self._invalidate_retriever()
        return deleted

    # ── question answering ────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        chat_history: list[HumanMessage | AIMessage] | None = None,
    ) -> dict:
        """Run the full RAG pipeline and return an answer with sources.

        If *chat_history* is provided the retriever is wrapped with a
        history-aware prompt that reformulates follow-up questions into
        standalone queries before retrieval.

        Args:
            question: The user's natural-language question.
            chat_history: Optional list of ``HumanMessage`` / ``AIMessage``
                          objects representing prior conversation turns.

        Returns:
            A dict with keys:

            - ``answer`` – the generated answer string.
            - ``sources`` – a list of source dicts, each containing
              ``document``, ``page`` (int or ``None``), and ``content``.

        Raises:
            Exception: Whatever the retriever or LLM raises (for example a
                connection error when Ollama is down).  Errors are not
                swallowed so callers can report them properly.
        """
        chat_history = chat_history or []
        qa_chain = self._build_chain(chat_history)
        result = qa_chain.invoke({"input": question, "chat_history": chat_history})

        answer: str = result.get("answer", "")
        sources = self._extract_sources(result.get("context", []))
        logger.info(
            "Answered question with %d source(s): %.80s…",
            len(sources),
            answer,
        )
        return {"answer": answer, "sources": sources}

    def stream(
        self,
        question: str,
        chat_history: list[HumanMessage | AIMessage] | None = None,
    ) -> Iterator[dict]:
        """Like :meth:`ask`, but yield the answer token by token.

        Yields event dicts in this order:

        - one ``{"type": "sources", "sources": [...]}`` once retrieval is done
        - many ``{"type": "token", "content": "..."}`` as the LLM generates
        """
        chat_history = chat_history or []
        qa_chain = self._build_chain(chat_history)

        for chunk in qa_chain.stream({"input": question, "chat_history": chat_history}):
            if "context" in chunk:
                yield {"type": "sources", "sources": self._extract_sources(chunk["context"])}
            if chunk.get("answer"):
                yield {"type": "token", "content": chunk["answer"]}

    # ── chain builders ────────────────────────────────────────────────────

    def _get_retriever(self):
        """Return the cached retriever, building it if needed."""
        with self._retriever_lock:
            if self._retriever is None:
                self._retriever = self._retriever_factory.get_retriever()
            return self._retriever

    def _invalidate_retriever(self) -> None:
        """Force the retriever to be rebuilt on the next question."""
        with self._retriever_lock:
            self._retriever = None

    def _build_chain(self, chat_history: list):
        """Build the retrieval → generation chain for one question.

        Adds the follow-up reformulation step only when there is history,
        which saves an LLM call on the first question of a conversation.
        """
        retriever = self._get_retriever()
        if chat_history:
            retriever = self._build_history_aware_retriever(retriever)
        return self._build_qa_chain(retriever)

    def _build_history_aware_retriever(self, base_retriever):
        """Wrap *base_retriever* so it reformulates follow-up questions.

        Args:
            base_retriever: The retriever to augment with history
                            awareness.

        Returns:
            A history-aware retriever.
        """
        contextualize_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _CONTEXTUALIZE_SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        return create_history_aware_retriever(
            self._llm,
            base_retriever,
            contextualize_prompt,
        )

    def _build_qa_chain(self, retriever):
        """Build the full retrieval → generation chain.

        Args:
            retriever: A LangChain retriever instance.

        Returns:
            A LangChain ``Runnable`` chain that accepts ``input`` and
            ``chat_history`` keys.
        """
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _QA_SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        stuff_chain = create_stuff_documents_chain(self._llm, qa_prompt)
        return create_retrieval_chain(retriever, stuff_chain)

    # ── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _make_source_id(file_path: str) -> str:
        """Derive a stable source identifier from a file path.

        Uses the filename stem combined with a short hash of the full
        path to avoid collisions when files in different directories
        share the same name.

        Args:
            file_path: Path to the document file.

        Returns:
            A human-readable, deterministic source ID string.
        """
        path = Path(file_path)
        path_hash = hashlib.md5(
            str(path.resolve()).encode(),
            usedforsecurity=False,
        ).hexdigest()[:8]
        return f"{path.stem}_{path_hash}"

    @staticmethod
    def _extract_sources(context_docs: list[Document]) -> list[dict]:
        """Convert retrieved context documents into a serialisable list.

        Args:
            context_docs: ``Document`` objects returned by the retriever.

        Returns:
            A list of dicts with ``document``, ``page``, and ``content``
            keys.
        """
        seen: set[str] = set()
        sources: list[dict] = []

        for doc in context_docs:
            meta = doc.metadata or {}
            source_name = meta.get("source", "unknown")
            page = meta.get("page", None)

            # Cast page to int when available.
            if page is not None:
                try:
                    page = int(page)
                except (TypeError, ValueError):
                    page = None

            # Deduplicate by (source, page, content-hash).
            content_preview = doc.page_content[:200]
            dedup_key = f"{source_name}:{page}:{hash(content_preview)}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            sources.append(
                {
                    "document": source_name,
                    "page": page,
                    "content": doc.page_content,
                }
            )

        return sources
