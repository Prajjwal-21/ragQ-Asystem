"""
LLM factory for the RAG-Based Q&A System.

Provides a configured ChatOllama instance backed by the model,
temperature, and endpoint specified in the application settings.
"""

import json
import urllib.request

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
        # Stops a runaway generation from holding a request open indefinitely.
        num_predict=settings.llm_max_tokens,
        base_url=settings.ollama_base_url,
    )


def check_ollama(
    base_url: str,
    models: list[str],
    timeout: float = 2.0,
) -> tuple[bool, list[str]]:
    """Check that Ollama is reachable and the given models are pulled.

    Args:
        base_url: Ollama server URL.
        models: Model names that must be available, e.g. ``["llama3.2"]``.
        timeout: Seconds to wait for Ollama before giving up.

    Returns:
        ``(reachable, missing_models)``.  When Ollama cannot be reached every
        model is reported as missing.
    """
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.load(resp)
    except (OSError, ValueError):
        return False, list(models)

    available = {m.get("name", "") for m in data.get("models", [])}
    # Ollama lists untagged pulls as "<name>:latest".
    missing = [m for m in models if m not in available and f"{m}:latest" not in available]
    return True, missing
