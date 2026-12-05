# Retrieval evaluation

- Corpus: `2022_state_of_the_union.txt`, `2023_state_of_the_union.txt`, `2024_state_of_the_union.txt`, 151 chunks (CharacterTextSplitter, 1000 chars, 200 overlap)
- Eval set: 176 questions (74 lexical, 102 paraphrase), `eval/eval_set_hard.json`
- Embeddings: openai
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, rescoring the top 20 first-stage candidates
- Hybrid: BM25 and Chroma each return 20 candidates, fused with RRF (c=60, weights 0.5/0.5)

## All questions

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | top-1 from wrong speech | ms/query |
|---|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.693 | 0.869 | 0.960 | 0.989 | 0.792 | 0.227 | 324 |
| bm25 only | 0.784 | 0.875 | 0.892 | 0.920 | 0.835 | 0.170 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.801 | 0.892 | 0.926 | 0.983 | 0.859 | 0.131 | 337 |
| hybrid, dense-weighted 0.3/0.7 | 0.767 | 0.892 | 0.938 | 0.994 | 0.840 | 0.170 | 317 |
| dense + rerank | 0.881 | 0.977 | 0.989 | 1.000 | 0.929 | 0.068 | 1191 |
| hybrid + rerank | 0.875 | 0.977 | 0.983 | 0.994 | 0.925 | 0.074 | 1209 |

## Lexical questions (share rare terms with the answer)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.703 | 0.878 | 0.973 | 0.986 | 0.803 | 324 |
| bm25 only | 0.865 | 0.973 | 0.986 | 1.000 | 0.922 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.851 | 0.959 | 0.986 | 1.000 | 0.908 | 337 |
| hybrid, dense-weighted 0.3/0.7 | 0.811 | 0.946 | 0.986 | 1.000 | 0.881 | 317 |
| dense + rerank | 0.946 | 1.000 | 1.000 | 1.000 | 0.968 | 1191 |
| hybrid + rerank | 0.932 | 1.000 | 1.000 | 1.000 | 0.959 | 1209 |

## Paraphrase questions (reworded, few shared terms)

| system | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| dense (Chroma only) | 0.686 | 0.863 | 0.951 | 0.990 | 0.784 | 324 |
| bm25 only | 0.725 | 0.804 | 0.824 | 0.863 | 0.772 | 0 |
| hybrid (BM25 + Chroma, RRF) | 0.765 | 0.843 | 0.882 | 0.971 | 0.823 | 337 |
| hybrid, dense-weighted 0.3/0.7 | 0.735 | 0.853 | 0.902 | 0.990 | 0.810 | 317 |
| dense + rerank | 0.833 | 0.961 | 0.980 | 1.000 | 0.901 | 1191 |
| hybrid + rerank | 0.833 | 0.961 | 0.971 | 0.990 | 0.900 | 1209 |

Run on Windows, CPU only: Python 3.12.7, torch 2.15.0+cpu, langchain 1.5.2, sentence-transformers 6.3.0, chromadb 1.5.9. OpenAI latency includes the embedding API call for each query.
