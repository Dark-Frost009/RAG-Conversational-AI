# Retrieval evaluation

- Corpus: `2024_state_of_the_union.txt`, 48 chunks (CharacterTextSplitter, 1000 chars, 200 overlap)
- Eval set: 60 questions (35 lexical, 25 paraphrase), `eval/eval_set.json`
- Embeddings: huggingface
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, rescoring the top 20 first-stage candidates
- Hybrid: BM25 and Chroma each return 20 candidates, fused with RRF (c=60, weights 0.5/0.5)

## All questions

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.700 | 0.950 | 0.967 | 1.000 | 0.827 | 11 |
| bm25 only | 0.750 | 0.850 | 0.917 | 0.917 | 0.809 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.783 | 0.933 | 0.950 | 0.983 | 0.858 | 16 |
| hybrid, dense-weighted 0.3/0.7 | 0.733 | 0.917 | 0.950 | 0.983 | 0.832 | 17 |
| dense + rerank | 0.867 | 0.983 | 1.000 | 1.000 | 0.929 | 1041 |
| hybrid + rerank | 0.867 | 0.983 | 1.000 | 1.000 | 0.929 | 1043 |

## Lexical questions (share rare terms with the answer)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.657 | 0.943 | 0.971 | 1.000 | 0.805 | 11 |
| bm25 only | 0.971 | 1.000 | 1.000 | 1.000 | 0.986 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.914 | 1.000 | 1.000 | 1.000 | 0.952 | 16 |
| hybrid, dense-weighted 0.3/0.7 | 0.800 | 1.000 | 1.000 | 1.000 | 0.895 | 17 |
| dense + rerank | 0.943 | 1.000 | 1.000 | 1.000 | 0.971 | 1041 |
| hybrid + rerank | 0.943 | 1.000 | 1.000 | 1.000 | 0.971 | 1043 |

## Paraphrase questions (reworded, few shared terms)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.760 | 0.960 | 0.960 | 1.000 | 0.858 | 11 |
| bm25 only | 0.440 | 0.640 | 0.800 | 0.800 | 0.561 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.600 | 0.840 | 0.880 | 0.960 | 0.725 | 16 |
| hybrid, dense-weighted 0.3/0.7 | 0.640 | 0.800 | 0.880 | 0.960 | 0.743 | 17 |
| dense + rerank | 0.760 | 0.960 | 1.000 | 1.000 | 0.870 | 1041 |
| hybrid + rerank | 0.760 | 0.960 | 1.000 | 1.000 | 0.870 | 1043 |

Run on Windows, CPU only: Python 3.12.7, torch 2.15.0+cpu, langchain 1.5.2, sentence-transformers 6.3.0, chromadb 1.5.9. OpenAI latency includes the embedding API call for each query.
