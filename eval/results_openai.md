# Retrieval evaluation

- Corpus: `2024_state_of_the_union.txt`, 48 chunks (CharacterTextSplitter, 1000 chars, 200 overlap)
- Eval set: 60 questions (35 lexical, 25 paraphrase), `eval/eval_set.json`
- Embeddings: openai
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, rescoring the top 20 first-stage candidates
- Hybrid: BM25 and Chroma each return 20 candidates, fused with RRF (c=60, weights 0.5/0.5)

## All questions

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.850 | 1.000 | 1.000 | 1.000 | 0.919 | 346 |
| bm25 only | 0.750 | 0.850 | 0.917 | 0.917 | 0.809 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.833 | 0.933 | 0.933 | 1.000 | 0.889 | 326 |
| hybrid, dense-weighted 0.3/0.7 | 0.833 | 0.950 | 0.950 | 1.000 | 0.894 | 330 |
| dense + rerank | 0.883 | 0.983 | 1.000 | 1.000 | 0.938 | 1130 |
| hybrid + rerank | 0.867 | 0.983 | 1.000 | 1.000 | 0.929 | 1161 |

## Lexical questions (share rare terms with the answer)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.914 | 1.000 | 1.000 | 1.000 | 0.957 | 346 |
| bm25 only | 0.971 | 1.000 | 1.000 | 1.000 | 0.986 | 0 |
| hybrid (BM25 + Chroma, RRF) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 326 |
| hybrid, dense-weighted 0.3/0.7 | 0.943 | 1.000 | 1.000 | 1.000 | 0.971 | 330 |
| dense + rerank | 0.971 | 1.000 | 1.000 | 1.000 | 0.986 | 1130 |
| hybrid + rerank | 0.943 | 1.000 | 1.000 | 1.000 | 0.971 | 1161 |

## Paraphrase questions (reworded, few shared terms)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.760 | 1.000 | 1.000 | 1.000 | 0.867 | 346 |
| bm25 only | 0.440 | 0.640 | 0.800 | 0.800 | 0.561 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.600 | 0.840 | 0.840 | 1.000 | 0.733 | 326 |
| hybrid, dense-weighted 0.3/0.7 | 0.680 | 0.880 | 0.880 | 1.000 | 0.786 | 330 |
| dense + rerank | 0.760 | 0.960 | 1.000 | 1.000 | 0.870 | 1130 |
| hybrid + rerank | 0.760 | 0.960 | 1.000 | 1.000 | 0.870 | 1161 |

Run on Windows, CPU only: Python 3.12.7, torch 2.15.0+cpu, langchain 1.5.2, sentence-transformers 6.3.0, chromadb 1.5.9. OpenAI latency includes the embedding API call for each query.
