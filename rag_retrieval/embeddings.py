"""Embedding model factory."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

HF_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_DEFAULT = "text-embedding-3-small"


def get_embeddings(provider: str = "openai", model: str | None = None) -> Embeddings:
    """Return an embedding model.

    ``provider="openai"`` matches the notebook (needs OPENAI_API_KEY);
    ``provider="huggingface"`` runs locally for free.
    """
    provider = provider.lower()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model or OPENAI_DEFAULT)
    if provider in {"huggingface", "hf"}:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=model or HF_DEFAULT)
    raise ValueError(f"unknown embedding provider {provider!r}")
