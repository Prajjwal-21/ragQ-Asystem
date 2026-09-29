"""Dependency injection helpers for the FastAPI application.

Provides lazily-initialised singletons for the RAG chain and the session
store so that expensive setup happens once per process.  Tests replace
them through ``app.dependency_overrides``.
"""

from src.config import get_settings
from src.rag_chain import RAGChain
from src.session_store import SQLiteSessionStore

_rag_chain: RAGChain | None = None
_session_store: SQLiteSessionStore | None = None


def get_rag_chain() -> RAGChain:
    """Return the RAGChain singleton, creating it on first use."""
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


def get_session_store() -> SQLiteSessionStore:
    """Return the session store singleton, creating it on first use."""
    global _session_store
    if _session_store is None:
        _session_store = SQLiteSessionStore(get_settings().session_db_path)
    return _session_store
