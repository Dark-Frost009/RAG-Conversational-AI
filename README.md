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
- **LLM:** OpenAI `gpt-4o-mini` (the notebook first used `gpt-4.1-nano`, which OpenAI has since retired; swappable with open-source models via HuggingFace)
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

Run the offline tests (fake models, no API key) with `python -m pytest tests`.

## Chat app (sources, follow-ups, your own files)

```bash
streamlit run app.py        # on Windows you can also double-click run_app.bat
```

A browser tab opens with a chat window:

- **Sources with every answer.** The model sees numbered passages and cites them like `[1]`. Under each
  answer, a "Sources" box shows which file (and PDF page) each passage came from, with cited ones ticked.
- **Follow-up questions.** Ask "What did the president say about NATO in 2024?", then "what about 2023?".
  Before searching, the follow-up is rewritten into a standalone question using the chat history (the app
  shows what it searched for). If the question names a document, such as a year, the search is narrowed
  to that document.
- **Your own documents.** Drop PDF, `.txt` or `.md` files in the sidebar and ask about them. Untick the
  State of the Union box to chat with only your files. Scanned PDFs (pictures of text) are not supported.

The engine behind it is `rag_chat.RAGChat`, usable without the UI:

```python
from rag_chat import RAGChat, get_llm
from rag_retrieval import RetrievalConfig, get_embeddings

chat = RAGChat(get_llm(), get_embeddings("openai"), RetrievalConfig(mode="hybrid", k=4, use_reranker=True))
chat.add_files(["data/2023_state_of_the_union.txt", "data/2024_state_of_the_union.txt", "my_report.pdf"])
a = chat.ask("What did the president say about insulin?")
print(a.answer)
for s in a.cited_sources:
    print(s.number, s.label)
history = [{"role": "user", "content": a.question}, {"role": "assistant", "content": a.answer}]
print(chat.ask("and in 2023?", history).answer)
```

## Run it with Docker

Docker packs the app and everything it needs into one box, so you don't have to install Python or any
packages yourself.

**One-time setup:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and open it.

**Start the app (Windows):** double-click `run_docker.bat`. The first time takes 5 to 10 minutes while it
builds. Your browser then opens http://localhost:8501.

**Or from a terminal (any computer):**

```bash
docker compose up --build        # add -d to run it in the background
docker compose down              # stop it
```

**Your OpenAI key** is read from your computer's `OPENAI_API_KEY` setting, or from a `.env` file next to
`docker-compose.yml` (see `env.example`). It is passed in when the app starts and is never stored inside
the image. If neither is set, the app asks for the key in the browser.

Notes: uploaded documents live only while the browser tab is open, as in the normal app. The reranker
model is downloaded once and kept in a Docker volume (`model-cache`), so restarts are fast. The image
uses CPU-only PyTorch to stay small.

## Answer-quality evaluation

`python eval/answer_eval.py` grades the answers themselves, not only retrieval, with an LLM judge
(`gpt-4.1-mini`): correctness against each question's evidence quote, faithfulness (is every claim in the
answer supported by the passages the model saw), whether the citations point at the evidence, and whether
the model says "I don't know" for questions the speeches don't answer. It also scores 10 two-turn
conversations where the second question is a follow-up. See [`eval/README.md`](eval/README.md).

| system | single-turn correct (176) | follow-up correct (10) | false "I don't know" | unanswerable refused (12) |
|---|---|---|---|---|
| notebook baseline (Chroma k=3, no memory) | 0.866 | 0.50 | 6.8% | 12/12 |
| hybrid + rerank + follow-up memory (the app) | **0.940** | **0.95** | **1.7%** | 12/12 |

## Example

```
Q: What did the president say about Ketanji Brown Jackson?
A: [Grounded answer generated from the retrieved context of the source document]
```

## Possible Extensions

- Swap OpenAI embeddings/LLM for open-source models (Mistral, Zephyr, Llama) via HuggingFace
- Save the index to disk so uploaded files survive an app restart
- OCR for scanned PDFs
