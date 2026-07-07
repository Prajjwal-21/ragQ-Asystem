"""
LLM factory for the RAG-Based Q&A System.

Provides a configured ChatOllama instance backed by the model,
temperature, and endpoint specified in the application settings.
"""

from langchain_ollama import ChatOllama

from src.config import get_settings


def get_llm() -> ChatOllama:
    """Create and return a ``ChatOllama`` LLM instance.

    Model name, temperature, and the Ollama base URL are read from the
    centralised application ``Settings``.

    Returns:
        A ready-to-use ``ChatOllama`` object.
    """
    settings = get_settings()
    return ChatOllama(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.ollama_base_url,
    )
