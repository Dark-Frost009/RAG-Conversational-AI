"""Offline tests: fake embeddings and a fake cross-encoder, no downloads or API keys."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.evaluate import recall_at_k, reciprocal_rank  # noqa: E402
from rag_retrieval import (  # noqa: E402
    CHUNK_ID,
    RetrievalConfig,
    bm25_tokenize,
    build_retriever,
    load_and_split,
)


try:
    from langchain_classic.retrievers.document_compressors.cross_encoder import (
        BaseCrossEncoder,
    )
except ImportError:
    from langchain.retrievers.document_compressors.cross_encoder import BaseCrossEncoder


class KeywordCrossEncoder(BaseCrossEncoder):
    """Scores a (query, doc) pair by how many query tokens the doc contains."""

    def score(self, text_pairs):
        return [
            float(sum(t in bm25_tokenize(d) for t in bm25_tokenize(q)))
            for q, d in text_pairs
        ]


@pytest.fixture(scope="module")
def docs():
    return load_and_split(str(ROOT / "data/2024_state_of_the_union.txt"))


def ids(result):
    return [d.metadata[CHUNK_ID] for d in result]


def test_tokenizer_normalises_case_and_punctuation():
    assert bm25_tokenize("Ukraine. UKRAINE, the 1,500 agents; 8.2 percent") == [
        "ukraine", "ukraine", "1,500", "agents", "8.2", "percent",
    ]


def test_chunking_matches_notebook(docs):
    assert len(docs) > 10
    assert [d.metadata[CHUNK_ID] for d in docs] == list(range(len(docs)))
    assert all(len(d.page_content) <= 1000 for d in docs)


def test_hybrid_returns_k_unique_docs_and_finds_exact_term(docs):
    cfg = RetrievalConfig(mode="hybrid", k=3, fetch_k=10)
    retriever = build_retriever(docs, DeterministicFakeEmbedding(size=32), cfg)
    got = retriever.invoke("How many asylum officers would the border bill add?")
    assert len(got) == 3
    assert len(set(ids(got))) == 3
    # Fake embeddings are random, so a hit here must come from the BM25 side.
    assert any("4,300 more asylum officers" in d.page_content for d in got)


def test_reranker_reorders_and_truncates(docs):
    cfg = RetrievalConfig(mode="hybrid", k=2, fetch_k=10, use_reranker=True)
    retriever = build_retriever(
        docs, DeterministicFakeEmbedding(size=32), cfg, cross_encoder=KeywordCrossEncoder()
    )
    got = retriever.invoke("Senator Bob Casey shrinkflation bill")
    assert len(got) == 2
    assert "Bob Casey" in got[0].page_content


def test_dense_mode_is_plain_chroma(docs):
    cfg = RetrievalConfig(mode="dense", k=4)
    got = build_retriever(docs, DeterministicFakeEmbedding(size=32), cfg).invoke("NATO")
    assert len(got) == 4


def test_config_validation():
    with pytest.raises(ValueError):
        RetrievalConfig(mode="sparse")
    with pytest.raises(ValueError):
        RetrievalConfig(k=10, fetch_k=5)


def test_metrics():
    assert recall_at_k([5, 2, 9], {9}, 2) == 0.0
    assert recall_at_k([5, 2, 9], {9}, 3) == 1.0
    assert reciprocal_rank([5, 2, 9], {2, 9}) == 0.5
    assert reciprocal_rank([5, 2, 9], {7}) == 0.0


def test_eval_set_evidence_is_in_corpus(docs):
    import json

    items = json.loads((ROOT / "eval/eval_set.json").read_text(encoding="utf-8"))["items"]
    assert len(items) >= 50
    for item in items:
        assert any(item["evidence"] in d.page_content for d in docs), item["id"]


def test_load_corpus_numbers_chunks_globally_and_tags_source():
    from rag_retrieval import load_corpus

    paths = [str(ROOT / f"data/{y}_state_of_the_union.txt") for y in (2022, 2023, 2024)]
    docs = load_corpus(paths)
    assert [d.metadata[CHUNK_ID] for d in docs] == list(range(len(docs)))
    assert {d.metadata["source"] for d in docs} == {
        f"{y}_state_of_the_union.txt" for y in (2022, 2023, 2024)
    }


def test_hard_eval_set_evidence_is_in_corpus():
    import json

    from rag_retrieval import load_corpus

    data = json.loads((ROOT / "eval/eval_set_hard.json").read_text(encoding="utf-8"))
    docs = load_corpus([str(ROOT / s) for s in data["sources"]])
    assert len(data["items"]) >= 150
    for item in data["items"]:
        assert any(item["evidence"] in d.page_content for d in docs), item["id"]
