"""
Embedding model factory for the RAG-Based Q&A System.

Provides a configured OllamaEmbeddings instance backed by
the model and endpoint specified in the application settings.
"""

from langchain_ollama import OllamaEmbeddings

from src.config import get_settings


def get_embedding_model() -> OllamaEmbeddings:
    """Create and return an ``OllamaEmbeddings`` instance.

    The embedding model name and Ollama base URL are read from the
    centralised application ``Settings``.

    Returns:
        A ready-to-use ``OllamaEmbeddings`` object.
    """
    settings = get_settings()
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )
