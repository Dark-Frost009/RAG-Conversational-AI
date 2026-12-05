"""Retrieval components for the RAG pipeline: dense, BM25, hybrid RRF, reranking."""

import os

# Anaconda ships TensorFlow with Keras 3, which makes `transformers` (used by the
# reranker and local embeddings) refuse to import. This project only uses PyTorch.
os.environ.setdefault("USE_TF", "0")

from .config import RetrievalConfig
from .embeddings import get_embeddings
from .retrievers import (
    CHUNK_ID,
    TopKRetriever,
    bm25_tokenize,
    build_bm25_retriever,
    build_cross_encoder,
    build_dense_retriever,
    build_retriever,
    load_and_split,
    load_corpus,
)

__all__ = [
    "CHUNK_ID",
    "RetrievalConfig",
    "TopKRetriever",
    "bm25_tokenize",
    "build_bm25_retriever",
    "build_cross_encoder",
    "build_dense_retriever",
    "build_retriever",
    "get_embeddings",
    "load_and_split",
    "load_corpus",
]
