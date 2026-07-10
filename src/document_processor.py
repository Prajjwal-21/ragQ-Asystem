"""
Document processing module for the RAG-Based Q&A System.

Handles loading documents from various file formats (.pdf, .txt, .md)
and splitting them into manageable chunks for embedding and retrieval.
"""

import logging
import os
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings

logger = logging.getLogger(__name__)

# Maps file extensions to their corresponding LangChain loader classes.
_LOADER_MAP: dict[str, type] = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}


class DocumentProcessor:
    """Loads documents from disk and splits them into retrieval-ready chunks.

    Supports PDF, plain-text, and Markdown files.  Chunk size and overlap
    are read from the application ``Settings`` so they stay consistent
    across the entire pipeline.

    Example::

        processor = DocumentProcessor()
        chunks = processor.process("data/uploads/paper.pdf")
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        settings = get_settings()
        self._chunk_size: int = chunk_size if chunk_size is not None else settings.chunk_size
        self._chunk_overlap: int = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            length_function=len,
            add_start_index=True,
        )

    # ── public API ────────────────────────────────────────────────────────

    def load_document(self, file_path: str) -> list[Document]:
        """Load a single document from *file_path*.

        The loader is selected automatically based on the file extension.

        Args:
            file_path: Absolute or relative path to the file.

        Returns:
            A list of ``Document`` objects (one per page for PDFs, one for
            plain-text / Markdown files).

        Raises:
            FileNotFoundError: If *file_path* does not exist.
            ValueError: If the file extension is not supported.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = path.suffix.lower()
        loader_cls = _LOADER_MAP.get(ext)
        if loader_cls is None:
            supported = ", ".join(sorted(_LOADER_MAP.keys()))
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported types: {supported}"
            )

        logger.info("Loading document: %s (type=%s)", file_path, ext)
        loader = loader_cls(str(path))
        documents = loader.load()

        # Ensure every document carries its source path in metadata.
        for doc in documents:
            doc.metadata.setdefault("source", str(path))

        logger.info("Loaded %d page(s) from %s", len(documents), file_path)
        return documents

    def load_directory(
        self,
        dir_path: str,
        glob: str = "**/*.*",
    ) -> list[Document]:
        """Batch-load all supported documents under *dir_path*.

        Args:
            dir_path: Path to the root directory.
            glob: Glob pattern passed to ``DirectoryLoader``.
                  Defaults to ``**/*.*`` (all files, recursively).

        Returns:
            A flat list of ``Document`` objects from every loaded file.

        Raises:
            FileNotFoundError: If *dir_path* does not exist.
        """
        if not os.path.isdir(dir_path):
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        all_documents: list[Document] = []
        for ext, loader_cls in _LOADER_MAP.items():
            ext_glob = f"**/*{ext}"
            try:
                loader = DirectoryLoader(
                    dir_path,
                    glob=ext_glob,
                    loader_cls=loader_cls,
                    show_progress=True,
                    use_multithreading=True,
                )
                docs = loader.load()
                all_documents.extend(docs)
                logger.info(
                    "Loaded %d document(s) with extension '%s' from %s",
                    len(docs),
                    ext,
                    dir_path,
                )
            except Exception:
                logger.warning(
                    "Failed to load '%s' files from %s",
                    ext,
                    dir_path,
                    exc_info=True,
                )

        logger.info(
            "Total documents loaded from directory %s: %d",
            dir_path,
            len(all_documents),
        )
        return all_documents

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """Split *documents* into smaller, overlapping chunks.

        Uses ``RecursiveCharacterTextSplitter`` configured with the
        application's ``chunk_size`` and ``chunk_overlap`` settings.

        Args:
            documents: Documents to split.

        Returns:
            A list of chunked ``Document`` objects, each carrying the
            original metadata plus a ``start_index`` field.
        """
        if not documents:
            logger.warning("chunk_documents called with an empty list")
            return []

        chunks = self._splitter.split_documents(documents)
        logger.info(
            "Split %d document(s) into %d chunk(s) "
            "(chunk_size=%d, overlap=%d)",
            len(documents),
            len(chunks),
            self._chunk_size,
            self._chunk_overlap,
        )
        return chunks

    def process(self, file_path: str) -> list[Document]:
        """Load a document and chunk it in a single call.

        This is a convenience wrapper around :meth:`load_document` followed
        by :meth:`chunk_documents`.

        Args:
            file_path: Path to the document file.

        Returns:
            A list of chunked ``Document`` objects ready for embedding.
        """
        documents = self.load_document(file_path)
        return self.chunk_documents(documents)
