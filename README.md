# RAG-Based Conversational AI

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline that answers questions grounded in a source document, built to reduce hallucination compared to a raw LLM call.

## Overview

The system ingests a document (plain text/PDF), splits it into overlapping chunks, embeds those chunks, stores them in a vector database, and retrieves the most relevant chunks at query time to ground an LLM's answer — refusing to answer when the context doesn't contain the information.

## Architecture

```
Document → Text Splitter → Embedding Model → ChromaDB (Vector Store) ─┐
                        └──────────────────→ BM25 index ─────────────┤
                                                                      │
User Question ──► BM25 top-20 + Chroma top-20 ──► Reciprocal Rank Fusion (EnsembleRetriever)
                                                                      │
                                         optional cross-encoder reranker (top-20 → top-k)
                                                                      ▼
                          Prompt Template (context + question) → LLM → Answer
```

## Tech Stack

- **Orchestration:** LangChain
- **Vector Store:** ChromaDB
- **Embeddings:** OpenAI `text-embedding-3-small`
- **LLM:** OpenAI `gpt-4.1-nano` (swappable with open-source models via HuggingFace)
- **Chunking:** `CharacterTextSplitter` — 1,000-character chunks, 200-character overlap
- **Retrieval:** hybrid BM25 (`rank_bm25`) + ChromaDB, fused with LangChain's `EnsembleRetriever` (RRF)
- **Reranking (optional):** cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Key Implementation Details

- **Grounded answers only:** the prompt template explicitly instructs the model to say "I don't know" rather than fabricate an answer when the retrieved context doesn't cover the question.
- **Retrieval:** `rag_retrieval.build_retriever` returns a normal LangChain retriever in one of three setups,
  chosen by `RetrievalConfig` or environment variables:
  - `mode="dense"`: the original Chroma top-k similarity search
  - `mode="hybrid"` (default): BM25 and Chroma each fetch 20 candidates, fused with weighted reciprocal rank fusion
  - `use_reranker=True` / `USE_RERANKER=true`: a cross-encoder rescores the candidates and keeps the best k

  ```python
  from rag_retrieval import RetrievalConfig, build_retriever
  retriever = build_retriever(texts, openai_emb, RetrievalConfig(mode="hybrid", k=3, use_reranker=True))
  ```
- **Also prototyped:** raw ChromaDB collections and cosine-similarity search independently, to understand vector-store internals before building the LangChain-managed pipeline.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then add your own OPENAI_API_KEY
```

Run the notebook `RAG_Application.ipynb` end to end in Jupyter or Colab. The source document is in
`data/2024_state_of_the_union.txt` (copy it next to the notebook, or change the path in the loading cell).

> **Note:** This project requires your own OpenAI API key. Never commit your `.env` file or hardcode API keys in source/notebooks — this repo's `.gitignore` excludes `.env` by default.

## Retrieval evaluation

`python eval/evaluate.py` measures recall@k and MRR on hand-labeled questions (see
[`eval/README.md`](eval/README.md) for how they were built). On the harder set (2022 to 2024 State of the Union
speeches, 151 chunks, 176 questions) with the notebook's OpenAI embeddings:

| system | recall@1 | recall@3 | MRR@10 |
|---|---|---|---|
| Chroma only (baseline) | 0.693 | 0.869 | 0.792 |
| Hybrid BM25 + Chroma (RRF) | 0.801 | 0.892 | 0.859 |
| Chroma + cross-encoder rerank | **0.881** | **0.977** | **0.929** |
| Hybrid + cross-encoder rerank | 0.875 | **0.977** | 0.925 |

With free local MiniLM embeddings, hybrid + rerank is the best setup (recall@1 0.864, up from 0.506).

Run the offline tests with `python -m pytest tests`.

## Example

```
Q: What did the president say about Ketanji Brown Jackson?
A: [Grounded answer generated from the retrieved context of the source document]
```

## Possible Extensions

- Swap OpenAI embeddings/LLM for open-source models (Mistral, Zephyr, Llama) via HuggingFace
- Add PDF/JSON document loaders
- Add conversational memory for multi-turn chat
- Evaluate answer quality end to end with RAGAS metrics
