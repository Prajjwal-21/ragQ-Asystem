"""Dependency injection helpers for the FastAPI application.

Provides a lazily-initialised RAGChain singleton so that the expensive
initialisation (loading models, connecting to the vector store) happens
only once during the application lifespan.
"""

from src.rag_chain import RAGChain

_rag_chain: RAGChain | None = None


def get_rag_chain() -> RAGChain:
    """Return the existing RAGChain singleton.

    Raises:
        RuntimeError: If called before ``initialize_rag_chain``.
    """
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain


def initialize_rag_chain() -> RAGChain:
    """Create (or re-create) the global RAGChain instance.

    Intended to be called once during the application lifespan startup.
    """
    global _rag_chain
    _rag_chain = RAGChain()
    return _rag_chain
