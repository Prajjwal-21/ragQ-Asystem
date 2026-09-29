"""
Centralized configuration module for the RAG-Based Q&A System.

Uses pydantic-settings to load configuration from environment variables
and .env files with sensible defaults for local development.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file.

    All settings have sensible defaults for local development with Ollama
    and ChromaDB. Override via environment variables or a .env file.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # Tolerate stale or unrelated keys in .env instead of refusing to start.
        extra="ignore",
    )

    # ── Ollama ────────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1024

    # ── ChromaDB ──────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "documents"

    # ── RAG ───────────────────────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retriever_k: int = 5
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_top_n: int = 3

    # ── API ───────────────────────────────────────────────────────────────
    upload_dir: str = "./data/uploads"
    max_file_size_mb: int = 50
    session_db_path: str = "./data/sessions.db"
    cors_origins: list[str] = ["*"]

    # ── Features ──────────────────────────────────────────────────────────
    enable_reranking: bool = False
    enable_hybrid_search: bool = False


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton of the application settings.

    The first call creates the ``Settings`` instance (reading env / .env);
    subsequent calls return the same object without re-parsing.
    """
    return Settings()
