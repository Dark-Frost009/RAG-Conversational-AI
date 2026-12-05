# Retrieval evaluation

- Corpus: `2022_state_of_the_union.txt`, `2023_state_of_the_union.txt`, `2024_state_of_the_union.txt`, 151 chunks (CharacterTextSplitter, 1000 chars, 200 overlap)
- Eval set: 176 questions (74 lexical, 102 paraphrase), `eval/eval_set_hard.json`
- Embeddings: huggingface
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, rescoring the top 20 first-stage candidates
- Hybrid: BM25 and Chroma each return 20 candidates, fused with RRF (c=60, weights 0.5/0.5)

## All questions

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | top-1 from wrong speech | ms/query |
|---|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.506 | 0.744 | 0.852 | 0.938 | 0.648 | 0.347 | 21 |
| bm25 only | 0.784 | 0.875 | 0.892 | 0.920 | 0.835 | 0.170 | 1 |
| hybrid (BM25 + Chroma, RRF) | 0.665 | 0.864 | 0.920 | 0.977 | 0.774 | 0.239 | 23 |
| hybrid, dense-weighted 0.3/0.7 | 0.625 | 0.864 | 0.915 | 0.966 | 0.748 | 0.261 | 20 |
| dense + rerank | 0.841 | 0.949 | 0.960 | 0.972 | 0.893 | 0.097 | 1124 |
| hybrid + rerank | 0.864 | 0.972 | 0.983 | 0.989 | 0.916 | 0.074 | 1034 |

## Lexical questions (share rare terms with the answer)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.473 | 0.757 | 0.865 | 0.932 | 0.629 | 21 |
| bm25 only | 0.865 | 0.973 | 0.986 | 1.000 | 0.922 | 1 |
| hybrid (BM25 + Chroma, RRF) | 0.703 | 0.905 | 0.973 | 1.000 | 0.812 | 23 |
| hybrid, dense-weighted 0.3/0.7 | 0.649 | 0.919 | 0.959 | 0.959 | 0.772 | 20 |
| dense + rerank | 0.892 | 0.959 | 0.959 | 0.959 | 0.919 | 1124 |
| hybrid + rerank | 0.932 | 1.000 | 1.000 | 1.000 | 0.959 | 1034 |

## Paraphrase questions (reworded, few shared terms)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.529 | 0.735 | 0.843 | 0.941 | 0.662 | 21 |
| bm25 only | 0.725 | 0.804 | 0.824 | 0.863 | 0.772 | 1 |
| hybrid (BM25 + Chroma, RRF) | 0.637 | 0.833 | 0.882 | 0.961 | 0.746 | 23 |
| hybrid, dense-weighted 0.3/0.7 | 0.608 | 0.824 | 0.882 | 0.971 | 0.730 | 20 |
| dense + rerank | 0.804 | 0.941 | 0.961 | 0.980 | 0.874 | 1124 |
| hybrid + rerank | 0.814 | 0.951 | 0.971 | 0.980 | 0.884 | 1034 |

Run on Windows, CPU only: Python 3.12.7, torch 2.15.0+cpu, langchain 1.5.2, sentence-transformers 6.3.0, chromadb 1.5.9. OpenAI latency includes the embedding API call for each query.
