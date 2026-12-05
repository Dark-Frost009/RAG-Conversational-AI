"""Dense, BM25, hybrid (RRF) and reranked retrievers for the RAG pipeline."""

from __future__ import annotations

import os
import re
import uuid
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import CharacterTextSplitter

try:  # LangChain >= 1.0 moved the legacy retrievers to langchain-classic
    from langchain_classic.retrievers import (
        ContextualCompressionRetriever,
        EnsembleRetriever,
    )
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
except ImportError:  # LangChain 0.x
    from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
    from langchain.retrievers.document_compressors import CrossEncoderReranker

from .config import RetrievalConfig

CHUNK_ID = "chunk_id"


# --------------------------------------------------------------------------- #
# Document loading
# --------------------------------------------------------------------------- #
def load_and_split(
    path: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Read a text file and split it exactly like the notebook does.

    Each chunk gets a stable ``chunk_id`` in its metadata so results from
    different retrievers can be fused and evaluated by id.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    splitter = CharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    docs = splitter.create_documents([text])
    for i, doc in enumerate(docs):
        doc.metadata[CHUNK_ID] = i
    return docs


def load_corpus(
    paths: list[str], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Split several text files, numbering chunks globally and tagging each with its ``source``."""
    docs: list[Document] = []
    for path in paths:
        for doc in load_and_split(path, chunk_size, chunk_overlap):
            doc.metadata["source"] = os.path.basename(path)
            doc.metadata[CHUNK_ID] = len(docs)
            docs.append(doc)
    return docs


# --------------------------------------------------------------------------- #
# BM25
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
# Small, conservative stopword list: enough to stop "the/of/and" dominating
# BM25 scores on short queries without dropping content words.
_STOPWORDS = frozenset(
    """a an and are as at be been but by did do does for from had has have he her
    his how i if in into is it its me my no not of on or our she so than that the
    their them then there these they this to was we were what when where which who
    whom why will with would you your""".split()
)


def bm25_tokenize(text: str) -> list[str]:
    """Lowercase, keep alphanumerics (and numbers like 1,500 or 8.2), drop stopwords.

    The default ``BM25Retriever`` tokenizer is ``str.split``, which is
    case-sensitive and keeps punctuation glued to words ("Ukraine." !=
    "ukraine"), so it misses many exact-term matches.
    """
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def build_bm25_retriever(docs: list[Document], k: int) -> BaseRetriever:
    from langchain_community.retrievers import BM25Retriever

    return BM25Retriever.from_documents(docs, k=k, preprocess_func=bm25_tokenize)


# --------------------------------------------------------------------------- #
# Dense (Chroma)
# --------------------------------------------------------------------------- #
def build_dense_retriever(
    docs: list[Document],
    embeddings: Embeddings,
    k: int,
    collection_name: str | None = None,
    vector_store: Any = None,
) -> BaseRetriever:
    """Chroma similarity retriever (the original pipeline).

    Pass an existing ``vector_store`` to reuse one that is already populated.
    """
    if vector_store is None:
        from langchain_chroma import Chroma

        vector_store = Chroma.from_documents(
            docs,
            embedding=embeddings,
            collection_name=collection_name or f"rag-{uuid.uuid4().hex[:8]}",
        )
    return vector_store.as_retriever(search_kwargs={"k": k})


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class TopKRetriever(BaseRetriever):
    """Truncate another retriever's ranked output to ``k`` documents.

    ``EnsembleRetriever`` returns the whole fused union of its inputs, so we
    cut it back to the number of chunks we actually want.
    """

    base: BaseRetriever
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        docs = self.base.invoke(query, config={"callbacks": run_manager.get_child()})
        return docs[: self.k]


def build_cross_encoder(model_name: str):
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder

    return HuggingFaceCrossEncoder(model_name=model_name)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def build_retriever(
    docs: list[Document],
    embeddings: Embeddings | None = None,
    config: RetrievalConfig | None = None,
    *,
    dense_retriever: BaseRetriever | None = None,
    cross_encoder: Any = None,
) -> BaseRetriever:
    """Build the retriever described by ``config``.

    * ``mode="dense"``  -> Chroma top-k (original behaviour)
    * ``mode="hybrid"`` -> BM25 + Chroma, fused with weighted RRF
      (LangChain ``EnsembleRetriever``)
    * ``use_reranker``  -> the top ``fetch_k`` candidates from either mode are
      rescored by a cross-encoder and the best ``k`` are kept.

    ``dense_retriever`` and ``cross_encoder`` let callers reuse already-built
    components (the eval script does this to avoid re-embedding the corpus).
    The returned object is a normal LangChain retriever, so it drops straight
    into ``{"context": retriever, "question": RunnablePassthrough()} | ...``.
    """
    config = config or RetrievalConfig()
    # When reranking, retrieve a wider candidate pool for the reranker.
    n_candidates = config.fetch_k if config.use_reranker else config.k

    if config.mode == "dense":
        if dense_retriever is None:
            if embeddings is None:
                raise ValueError("embeddings are required for dense retrieval")
            dense_retriever = build_dense_retriever(docs, embeddings, n_candidates)
        else:
            dense_retriever.search_kwargs["k"] = n_candidates
        first_stage: BaseRetriever = dense_retriever
    else:
        if dense_retriever is None:
            if embeddings is None:
                raise ValueError("embeddings are required for hybrid retrieval")
            dense_retriever = build_dense_retriever(docs, embeddings, config.fetch_k)
        else:
            dense_retriever.search_kwargs["k"] = config.fetch_k
        bm25 = build_bm25_retriever(docs, k=config.fetch_k)
        ensemble = EnsembleRetriever(
            retrievers=[bm25, dense_retriever],
            weights=[config.bm25_weight, config.dense_weight],
            c=config.rrf_c,
            id_key=CHUNK_ID if all(CHUNK_ID in d.metadata for d in docs) else None,
        )
        first_stage = TopKRetriever(base=ensemble, k=n_candidates)

    if not config.use_reranker:
        return first_stage

    model = cross_encoder or build_cross_encoder(config.reranker_model)
    return ContextualCompressionRetriever(
        base_compressor=CrossEncoderReranker(model=model, top_n=config.k),
        base_retriever=first_stage,
    )
