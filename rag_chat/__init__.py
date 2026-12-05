"""Conversational RAG on top of ``rag_retrieval``: citations, follow-up memory, uploads."""

import os

os.environ.setdefault("USE_TF", "0")  # see rag_retrieval/__init__.py

from .documents import SUPPORTED_EXTENSIONS, load_file, split_documents
from .engine import ChatAnswer, RAGChat, Source, get_llm, is_dont_know, parse_citations

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "ChatAnswer",
    "RAGChat",
    "Source",
    "get_llm",
    "is_dont_know",
    "load_file",
    "parse_citations",
    "split_documents",
]
