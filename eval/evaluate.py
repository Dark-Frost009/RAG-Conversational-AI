"""Compare retrieval quality: Chroma-only vs hybrid (BM25 + Chroma, RRF) vs hybrid + rerank.

Usage (from the repo root):

    python eval/evaluate.py                       # local MiniLM embeddings, no API key
    python eval/evaluate.py --embeddings openai   # the notebook's text-embedding-3-small
    python eval/evaluate.py --eval-set eval/eval_set_hard.json   # 3 speeches, 176 questions

The eval set's ``sources`` list says which documents form the corpus.

Metrics, per query, using the ranked list of chunk ids each system returns:

* recall@k : 1 if any relevant chunk is in the top k, else 0, averaged over
             queries. Every question has one answer fact, so this is the share
             of questions whose answer reaches the LLM when it gets k chunks
             (also called hit rate).
* MRR@10   : mean of 1 / rank of the first relevant chunk (0 if none in top 10).

A chunk is relevant when it contains the question's ``evidence`` string (an
exact quote from the source). Relevance is recomputed from the evidence at run
time, so the labels stay correct if the chunking settings change.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rag_retrieval import (  # noqa: E402
    CHUNK_ID,
    RetrievalConfig,
    build_bm25_retriever,
    build_cross_encoder,
    build_dense_retriever,
    build_retriever,
    get_embeddings,
    load_corpus,
)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def first_relevant_rank(ranked_ids: list[int], relevant: set[int]) -> int | None:
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in relevant:
            return rank
    return None


def recall_at_k(ranked_ids: list[int], relevant: set[int], k: int) -> float:
    return 1.0 if any(cid in relevant for cid in ranked_ids[:k]) else 0.0


def reciprocal_rank(ranked_ids: list[int], relevant: set[int], k: int = 10) -> float:
    rank = first_relevant_rank(ranked_ids[:k], relevant)
    return 1.0 / rank if rank else 0.0


def summarize(rows: list[dict], ks: list[int], mrr_k: int) -> dict:
    out = {f"recall@{k}": statistics.mean(r[f"recall@{k}"] for r in rows) for k in ks}
    out[f"MRR@{mrr_k}"] = statistics.mean(r["rr"] for r in rows)
    out["n"] = len(rows)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--doc", action="append", default=None,
                   help="corpus file(s); defaults to the eval set's 'sources'")
    p.add_argument("--eval-set", default=str(REPO_ROOT / "eval/eval_set.json"))
    p.add_argument("--embeddings", default="huggingface", choices=["huggingface", "openai"])
    p.add_argument("--embedding-model", default=None)
    p.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--ks", default="1,3,5,10")
    p.add_argument("--fetch-k", type=int, default=20,
                   help="candidates per retriever before fusion / reranking")
    p.add_argument("--out", default=str(REPO_ROOT / "eval/results"))
    args = p.parse_args()

    if args.embeddings == "openai":
        try:
            from dotenv import load_dotenv

            load_dotenv(REPO_ROOT / ".env")
        except ImportError:
            pass
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set (put it in .env or the environment)")

    ks = sorted(int(k) for k in args.ks.split(","))
    max_k = ks[-1]

    eval_data = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    eval_set = eval_data["items"]
    sources = args.doc or [str(REPO_ROOT / s) for s in eval_data["sources"]]
    docs = load_corpus(sources)
    multi_source = len(sources) > 1
    for item in eval_set:
        item["relevant"] = {
            d.metadata[CHUNK_ID] for d in docs if item["evidence"] in d.page_content
        }
        if not item["relevant"]:
            sys.exit(f"{item['id']}: evidence not found in any chunk: {item['evidence']!r}")

    print(f"{len(docs)} chunks, {len(eval_set)} questions, embeddings={args.embeddings}")

    # Build the expensive parts once and share them between systems.
    from langchain_chroma import Chroma

    embeddings = get_embeddings(args.embeddings, args.embedding_model)
    t0 = time.perf_counter()
    vector_store = Chroma.from_documents(docs, embedding=embeddings,
                                         collection_name=f"eval-{os.getpid()}")
    print(f"indexed in {time.perf_counter() - t0:.1f}s")
    cross_encoder = build_cross_encoder(args.reranker_model)
    cross_encoder.score([("warm up", "the model before timing")])

    def dense():
        return build_dense_retriever(docs, embeddings, max_k, vector_store=vector_store)

    def cfg(mode: str, rerank: bool) -> RetrievalConfig:
        return RetrievalConfig(mode=mode, k=max_k, fetch_k=max(args.fetch_k, max_k),
                               use_reranker=rerank, reranker_model=args.reranker_model)

    systems = {
        # Baseline: the notebook's Chroma similarity search.
        "dense (Chroma only)": build_retriever(docs, config=cfg("dense", False),
                                               dense_retriever=dense()),
        "bm25 only": build_bm25_retriever(docs, k=max_k),
        "hybrid (BM25 + Chroma, RRF)": build_retriever(docs, config=cfg("hybrid", False),
                                                       dense_retriever=dense()),
        # Same fusion with more weight on the dense side (BM25 0.3 / dense 0.7).
        "hybrid, dense-weighted 0.3/0.7": build_retriever(
            docs,
            config=RetrievalConfig(mode="hybrid", k=max_k, fetch_k=max(args.fetch_k, max_k),
                                   bm25_weight=0.3, dense_weight=0.7),
            dense_retriever=dense()),
        "dense + rerank": build_retriever(docs, config=cfg("dense", True),
                                          dense_retriever=dense(),
                                          cross_encoder=cross_encoder),
        "hybrid + rerank": build_retriever(docs, config=cfg("hybrid", True),
                                           dense_retriever=dense(),
                                           cross_encoder=cross_encoder),
    }

    results: dict[str, dict] = {}
    per_query: dict[str, list[dict]] = {}
    for name, retriever in systems.items():
        rows, times = [], []
        for item in eval_set:
            t0 = time.perf_counter()
            got = retriever.invoke(item["question"])
            times.append(time.perf_counter() - t0)
            ranked = [d.metadata[CHUNK_ID] for d in got]
            row = {"id": item["id"], "type": item["type"], "ranked": ranked,
                   "rr": reciprocal_rank(ranked, item["relevant"], max_k)}
            if multi_source and got:
                # Top chunk came from a different speech than every relevant chunk.
                rel_sources = {docs[c].metadata["source"] for c in item["relevant"]}
                row["wrong_source_top1"] = got[0].metadata["source"] not in rel_sources
            for k in ks:
                row[f"recall@{k}"] = recall_at_k(ranked, item["relevant"], k)
            rows.append(row)
        per_query[name] = rows
        results[name] = {
            "all": summarize(rows, ks, max_k),
            **{t: summarize([r for r in rows if r["type"] == t], ks, max_k)
               for t in ("lexical", "paraphrase")},
            "ms_per_query": 1000 * statistics.mean(times),
        }
        if multi_source:
            results[name]["wrong_source_top1"] = statistics.mean(
                r.get("wrong_source_top1", False) for r in rows)

    # ------------------------------------------------------------------ report
    cols = [f"recall@{k}" for k in ks] + [f"MRR@{max_k}"]

    def table(split: str) -> str:
        extra = multi_source and split == "all"
        head = " | ".join(cols) + (" | top-1 from wrong speech" if extra else "")
        lines = [f"| system | {head} | ms/query |",
                 "|---" * (len(cols) + 2 + extra) + "|"]
        for name, res in results.items():
            vals = " | ".join(f"{res[split][c]:.3f}" for c in cols)
            if extra:
                vals += f" | {res['wrong_source_top1']:.3f}"
            lines.append(f"| {name} | {vals} | {res['ms_per_query']:.0f} |")
        return "\n".join(lines)

    n = {t: results["bm25 only"][t]["n"] for t in ("all", "lexical", "paraphrase")}
    report = "\n".join([
        "# Retrieval evaluation",
        "",
        f"- Corpus: {', '.join(f'`{Path(s).name}`' for s in sources)}, {len(docs)} chunks "
        "(CharacterTextSplitter, 1000 chars, 200 overlap)",
        f"- Eval set: {n['all']} questions ({n['lexical']} lexical, "
        f"{n['paraphrase']} paraphrase), `eval/{Path(args.eval_set).name}`",
        f"- Embeddings: {args.embeddings}"
        + (f" ({args.embedding_model})" if args.embedding_model else ""),
        f"- Reranker: `{args.reranker_model}`, rescoring the top {max(args.fetch_k, max_k)}"
        " first-stage candidates",
        "- Hybrid: BM25 and Chroma each return "
        f"{max(args.fetch_k, max_k)} candidates, fused with RRF (c=60, weights 0.5/0.5)",
        "",
        "## All questions", "", table("all"), "",
        "## Lexical questions (share rare terms with the answer)", "", table("lexical"), "",
        "## Paraphrase questions (reworded, few shared terms)", "", table("paraphrase"), "",
    ])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = Path(args.eval_set).stem.removeprefix("eval_set").strip("_")
    suffix = f"_{stem}_{args.embeddings}" if stem else f"_{args.embeddings}"
    Path(f"{out}{suffix}.md").write_text(report, encoding="utf-8")
    Path(f"{out}{suffix}.json").write_text(
        json.dumps({"summary": results, "per_query": per_query}, indent=2), encoding="utf-8"
    )
    print(report)
    print(f"wrote {out}{suffix}.md and {out}{suffix}.json")


if __name__ == "__main__":
    main()
