"""Conversational RAG on top of ``rag_retrieval``: citations, follow-up memory, uploads."""

import os

os.environ.setdefault("USE_TF", "0")  # see rag_retrieval/__init__.py

from .documents import SUPPORTED_EXTENSIONS, load_file, split_documents
from .engine import (
    ChatAnswer,
    RAGChat,
    SearchResult,
    Source,
    StreamingAnswer,
    get_llm,
    is_dont_know,
    llm_label,
    llm_provider,
    ollama_models,
    parse_citations,
    pick_ollama_model,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ChatAnswer",
    "RAGChat",
    "SearchResult",
    "Source",
    "StreamingAnswer",
    "get_llm",
    "is_dont_know",
    "llm_label",
    "llm_provider",
    "ollama_models",
    "pick_ollama_model",
    "load_file",
    "parse_citations",
    "split_documents",
]
