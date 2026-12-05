"""Retrieval configuration.

Every field can be overridden with an environment variable (shown in
brackets), so the notebook and the eval script share one source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in (None, "") else default


@dataclass
class RetrievalConfig:
    # Retrieval mode: "dense" (Chroma only, the original pipeline) or
    # "hybrid" (BM25 + Chroma fused with reciprocal rank fusion). [RETRIEVAL_MODE]
    mode: str = field(default_factory=lambda: os.getenv("RETRIEVAL_MODE", "hybrid"))

    # Number of chunks handed to the LLM. [RETRIEVAL_K]
    k: int = field(default_factory=lambda: _env_int("RETRIEVAL_K", 3))

    # Candidates each sub-retriever returns before fusion / reranking. [RETRIEVAL_FETCH_K]
    fetch_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_FETCH_K", 20))

    # RRF weights for the BM25 and dense retrievers. [BM25_WEIGHT, DENSE_WEIGHT]
    bm25_weight: float = field(default_factory=lambda: _env_float("BM25_WEIGHT", 0.5))
    dense_weight: float = field(default_factory=lambda: _env_float("DENSE_WEIGHT", 0.5))

    # RRF smoothing constant (60 is the value from the original RRF paper). [RRF_C]
    rrf_c: int = field(default_factory=lambda: _env_int("RRF_C", 60))

    # Optional cross-encoder reranker, applied after retrieval. [USE_RERANKER]
    use_reranker: bool = field(default_factory=lambda: _env_bool("USE_RERANKER", False))
    # [RERANKER_MODEL]
    reranker_model: str = field(
        default_factory=lambda: os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )

    def __post_init__(self) -> None:
        if self.mode not in {"dense", "hybrid"}:
            raise ValueError(f"mode must be 'dense' or 'hybrid', got {self.mode!r}")
        if self.k < 1 or self.fetch_k < self.k:
            raise ValueError("need 1 <= k <= fetch_k")
