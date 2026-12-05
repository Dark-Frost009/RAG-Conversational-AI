# Retrieval evaluation

`eval/evaluate.py` compares five retrieval setups on the same corpus and questions:

| system | what it is |
|---|---|
| dense (Chroma only) | the notebook's original retriever: Chroma similarity search |
| bm25 only | BM25 keyword search over the same chunks |
| hybrid (BM25 + Chroma, RRF) | LangChain `EnsembleRetriever` fusing both with reciprocal rank fusion |
| dense + rerank | Chroma top-20, rescored by a cross-encoder |
| hybrid + rerank | hybrid top-20, rescored by a cross-encoder |

## Run it

```bash
pip install -r requirements.txt
python eval/evaluate.py                       # free local embeddings (all-MiniLM-L6-v2)
python eval/evaluate.py --embeddings openai   # text-embedding-3-small, as in the notebook (needs OPENAI_API_KEY)
```

Results are written to `eval/results_<embeddings>.md` and `.json` (per-query rankings included).

## Results (local MiniLM embeddings, `results_huggingface.md`)

| system | recall@1 | recall@3 | recall@5 | MRR@10 |
|---|---|---|---|---|
| dense (Chroma only), baseline | 0.700 | 0.950 | 0.967 | 0.827 |
| hybrid (BM25 + Chroma, RRF) | 0.783 | 0.933 | 0.950 | 0.858 |
| hybrid + rerank | **0.867** | **0.983** | **1.000** | **0.929** |

What this shows on this document:

- **The reranker is the big win.** It lifts recall@1 from 0.70 to 0.87 and MRR from 0.83 to 0.93, at
  roughly 1 s per query on CPU for 20 candidates.
- **Hybrid on its own is a trade-off.** It ranks the answer first more often (recall@1 0.70 to 0.78) thanks
  to lexical questions (0.66 to 0.91), but on paraphrased questions BM25's misses pull the fused ranking
  down (MRR 0.86 to 0.73), so recall@3 dips slightly (0.95 to 0.93).
- **Dense + rerank scores the same as hybrid + rerank here.** With only 48 chunks, Chroma's top 20
  already holds the answer for every question, so BM25 adds no new candidates for the reranker. On a
  bigger corpus, where the dense top 20 can miss exact-term matches, hybrid is what keeps them in the pool.
- OpenAI embeddings (`--embeddings openai`) were not run yet because no API key was available.

## Metrics

- **recall@k**: share of questions where a chunk containing the answer is in the top k. Every question has
  one answer fact, so this equals hit rate: it tells you how often the LLM actually receives the answer
  when it gets k chunks (the notebook passes 3 or 4).
- **MRR@10**: mean of 1 / rank of the first answer-bearing chunk (0 if it is not in the top 10).

## How the eval set was made

There was no labeled set in the repo, so `eval_set.json` was built by hand from the source document
(`data/2024_state_of_the_union.txt`, the file the notebook loads):

1. 60 questions were written by reading the speech, each about one specific fact.
2. Each question carries an `evidence` string, an exact quote from the speech that answers it.
   A chunk counts as relevant if it contains that quote. Relevance is recomputed at run time, so the
   labels stay valid if chunk size or overlap change. (`relevant_chunk_ids` in the file is the
   reference labeling for the default 1000/200 chunking; 6 questions have two relevant chunks because
   of chunk overlap.)
3. Questions are tagged by style so the results show where each method helps:
   - **lexical** (35): the question reuses distinctive words from the answer, such as names, numbers or
     bill titles ("How many asylum officers would the border bill add?").
   - **paraphrase** (25): the question avoids the speech's wording ("How far has the rise in consumer
     prices fallen?" for "Inflation has dropped from 9% to 3%").

Caveats: one author wrote the questions, the corpus is small (48 chunks), and lexical questions
naturally favour BM25. Treat the numbers as a sanity check for this document, not a general benchmark.
