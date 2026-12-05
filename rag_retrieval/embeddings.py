"""Embedding model factory."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

HF_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_DEFAULT = "text-embedding-3-small"


OLLAMA_DEFAULT = "nomic-embed-text"


def get_embeddings(provider: str = "openai", model: str | None = None,
                   api_key: str | None = None) -> Embeddings:
    """Return an embedding model.

    ``provider="openai"`` matches the notebook (needs OPENAI_API_KEY, or ``api_key``);
    ``provider="huggingface"`` runs locally for free;
    ``provider="ollama"`` uses the Ollama app (``ollama pull nomic-embed-text`` first).
    """
    provider = provider.lower()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        kwargs = {"api_key": api_key} if api_key else {}
        return OpenAIEmbeddings(model=model or OPENAI_DEFAULT, **kwargs)
    if provider == "ollama":
        import os

        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=model or os.getenv("OLLAMA_EMBED_MODEL", OLLAMA_DEFAULT),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if provider in {"huggingface", "hf"}:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=model or HF_DEFAULT)
    raise ValueError(f"unknown embedding provider {provider!r}")
