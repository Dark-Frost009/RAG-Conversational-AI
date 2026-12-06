# RAG-Based Conversational AI

[![Tests](https://github.com/Dark-Frost009/RAG-Conversational-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/Dark-Frost009/RAG-Conversational-AI/actions/workflows/tests.yml)
[![Docker build](https://github.com/Dark-Frost009/RAG-Conversational-AI/actions/workflows/docker.yml/badge.svg)](https://github.com/Dark-Frost009/RAG-Conversational-AI/actions/workflows/docker.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Open the live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rag-conversational-ai-frosty.streamlit.app/)

A chat app that answers questions **only from your documents**, shows the sources for every answer, and
understands follow-up questions. Built on a **Retrieval-Augmented Generation (RAG)** pipeline with hybrid
search (BM25 + vectors) and an optional cross-encoder reranker, and measured with retrieval and
answer-quality evaluations.

**Try it online:** [rag-conversational-ai-frosty.streamlit.app](https://rag-conversational-ai-frosty.streamlit.app/) (bring your own OpenAI key).

![Demo: an answer streams in with citations, then a follow-up question](docs/images/demo.gif)

## Highlights

- **Answers stream in word by word**, like ChatGPT, with numbered citations like `[1]` that point to the exact passages.
- **Follow-up questions work** ("what about 2024?"): the question is rewritten using the chat history before searching.
- **Your own files**: drop in PDF, `.txt` or `.md` files and ask about them.
- **Hybrid retrieval**: BM25 keyword search + Chroma vector search, fused with reciprocal rank fusion, plus an optional cross-encoder reranker.
- **Measured, not guessed**: 176 hand-labeled questions. Recall@1 goes from 0.69 to 0.88, answer correctness from 0.87 to 0.94, and follow-up correctness from 0.50 to 0.95 (tables below).
- **Runs anywhere**: OpenAI (`gpt-4o-mini`) or a **free local model with Ollama**, plain Python or Docker, and safe to put online (visitors bring their own key).
- **Tested on every pull request**: offline test suite with fake models (no API key needed) runs in GitHub Actions.

## Results at a glance

**Retrieval** (2022 to 2024 State of the Union speeches, 151 chunks, 176 questions, OpenAI embeddings):

| system | recall@1 | recall@3 | MRR@10 |
|---|---|---|---|
| Chroma only (baseline) | 0.693 | 0.869 | 0.792 |
| Hybrid BM25 + Chroma (RRF) | 0.801 | 0.892 | 0.859 |
| Chroma + cross-encoder rerank | **0.881** | **0.977** | **0.929** |
| Hybrid + cross-encoder rerank | 0.875 | **0.977** | 0.925 |

**Answers** (graded by an LLM judge against each question's evidence):

| system | single-turn correct (176) | follow-up correct (10) | false "I don't know" | unanswerable refused (12) |
|---|---|---|---|---|
| notebook baseline (Chroma k=3, no memory) | 0.866 | 0.50 | 6.8% | 12/12 |
| hybrid + rerank + follow-up memory (the app) | **0.940** | **0.95** | **1.7%** | 12/12 |

How these were measured: [Retrieval evaluation](#retrieval-evaluation), [Answer-quality evaluation](#answer-quality-evaluation).

## Quick start

**On Windows, the easy way:** download this project (green **Code** button, then **Download ZIP**, and unzip
it), then double-click one of these:

| double-click | what it does | needs |
|---|---|---|
| `run_app.bat` | the chat app with OpenAI | an OpenAI API key (it asks for it, or reads `OPENAI_API_KEY`) |
| `run_app_free.bat` | the chat app with a **free model on your own computer** | the [Ollama](https://ollama.com/download) app (the first run downloads a 2 GB model) |
| `run_docker.bat` | the chat app inside Docker | [Docker Desktop](https://www.docker.com/products/docker-desktop/) |

**From a terminal (any computer):**

```bash
pip install -r requirements.txt
cp env.example .env          # then put your OpenAI key in .env
streamlit run app.py
```

![The chat app: an answer with its sources opened](docs/images/chat.png)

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
- **LLM:** OpenAI `gpt-4o-mini` (the notebook first used `gpt-4.1-nano`, which OpenAI has since retired), or any local model through **Ollama** (`llama3.2` by default)
- **UI:** Streamlit chat with token streaming
- **CI:** GitHub Actions (offline pytest suite on every PR, Docker build check)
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
cp env.example .env   # then add your own OPENAI_API_KEY
```

Run the notebook `RAG_Application.ipynb` end to end in Jupyter or Colab. The source document is in
`data/2024_state_of_the_union.txt` (copy it next to the notebook, or change the path in the loading cell).

> **Note:** This project requires your own OpenAI API key. Never commit your `.env` file or hardcode API keys in source/notebooks — this repo's `.gitignore` excludes `.env` by default.

## Retrieval evaluation

`python eval/evaluate.py` measures recall@k and MRR on hand-labeled questions (see
[`eval/README.md`](eval/README.md) for how they were built). On the harder set (2022 to 2024 State of the Union
speeches, 151 chunks, 176 questions) with the notebook's OpenAI embeddings, the results are in the
[table at the top](#results-at-a-glance). With free local MiniLM embeddings, hybrid + rerank is the best setup (recall@1 0.864, up from 0.506).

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

Here it is answering a question, showing its sources, handling the follow-up "what about 2022?", and
refusing a question the speeches don't answer:

![Tour: a cited answer, a follow-up about 2022, and "I don't know" for an off-topic question](docs/images/tour.gif)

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

## Streaming answers

The app shows each answer as the model writes it. Under the hood, `RAGChat.ask_stream` does the follow-up
rewriting and the search first, then streams the answer; when the stream ends you get the same
`ChatAnswer` (answer, sources, citations) as `ask` returns:

```python
stream = chat.ask_stream("What did the president say about insulin?")
for piece in stream:
    print(piece, end="", flush=True)
print(stream.result.cited)   # e.g. [1, 3]
```

## Free local model with Ollama

You can run the whole thing for free, with nothing sent to OpenAI:

1. Install [Ollama](https://ollama.com/download) and open it.
2. Double-click `run_app_free.bat` (Windows). It downloads the `llama3.2` model the first time (about 2 GB)
   and starts the app.

From a terminal it is the same as the normal app with one setting changed:

```bash
ollama pull llama3.2
LLM_PROVIDER=ollama streamlit run app.py      # Windows PowerShell: $env:LLM_PROVIDER="ollama"; streamlit run app.py
```

With `LLM_PROVIDER=ollama` the app uses local MiniLM embeddings too (`EMBEDDINGS_PROVIDER=ollama` switches to
Ollama's `nomic-embed-text`). Pick another model with `OLLAMA_MODEL`, for example `qwen2.5:7b`. Small local
models are faster to download but follow the "cite your sources" instructions less reliably than
`gpt-4o-mini`. In Docker, set `LLM_PROVIDER=ollama` and the container talks to Ollama on your computer.

### Compare two AIs side by side

Not sure which AI to use? Turn on **⚖️ Compare two AIs side by side** in the sidebar and pick a
**Left answer** and a **Right answer**. Every question is then answered by both, next to each other, from
the same search results (the documents are searched only once). Under each answer you see which sources
it used and how long it took. Follow-up questions continue from the left answer.

What you can pick depends on where the app runs:

- **On the website** (visitors use their own OpenAI key): OpenAI models, for example the cheap
  `gpt-4o-mini` against the newer `gpt-6-luna` or `gpt-6.2-sol`. Change the list with
  `COMPARE_MODELS=gpt-4o-mini,gpt-6-luna,gpt-6.2-sol`.
- **On your own computer**: the same OpenAI models, plus every model you have in the Ollama app
  (keep Ollama open; the app checks once when the page opens).

If only one AI is available (for example the free app with no OpenAI key set), the switch is hidden.
Each answer is a separate AI call, so on OpenAI a compared question costs about twice as much.

## Put it online for free

[Streamlit Community Cloud](https://streamlit.io/cloud) hosts Streamlit apps from a GitHub repo for free.

**First, the cost question.** If you put your own OpenAI key on a public website, every visitor's question is
paid by you. So by default the online app **asks each visitor for their own OpenAI key**. Their key stays in
their browser tab and is never shared with other visitors. You pay nothing.

![What visitors of the public link see first: a box for their own OpenAI key](docs/images/key-screen.png)

**Steps (about 5 minutes):**

1. Go to [share.streamlit.io](https://share.streamlit.io) and click **Continue with GitHub**. Allow it to see your repositories.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Fill in: Repository `Dark-Frost009/RAG-Conversational-AI`, Branch `main`, Main file path `app.py`.
   Optionally pick a nice web address under **App URL**.
4. Click **Deploy**. The first start takes a few minutes while it installs everything. You then get a link
   like `https://your-name.streamlit.app` to share.

Don't add any secrets, and visitors use their own keys.

**Optional: let people try it without a key.** In the app's **Settings > Secrets**, add:

```toml
OPENAI_API_KEY = "sk-...your key..."
APP_PASSWORD = "pick-a-password"
MAX_QUESTIONS = "20"
```

Now visitors either paste their own key or type the password (give it to, say, a recruiter), and each
password session can ask at most 20 questions on your key. Also set a monthly
[spending limit](https://platform.openai.com/settings/organization/limits) on your OpenAI account.

The same settings work anywhere (Docker, Render, your own server): `REQUIRE_OWN_KEY=1` forces "bring your own
key" even when a server key is set, `APP_PASSWORD` adds the password option, `MAX_QUESTIONS` caps questions
per browser tab on the server key.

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

## Tests

```bash
python -m pytest tests
```

The tests use fake models and fake embeddings, so they need no API key and no downloads. They cover
retrieval, citations, follow-up rewriting, streaming, uploads, the Ollama switch, the key/password screen and
the Streamlit app itself. GitHub Actions runs them on every pull request
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)).

The README screenshots and GIF are made from the real app with `python scripts/record_demo.py`.

## Answer-quality evaluation

`python eval/answer_eval.py` grades the answers themselves, not only retrieval, with an LLM judge
(`gpt-4.1-mini`): correctness against each question's evidence quote, faithfulness (is every claim in the
answer supported by the passages the model saw), whether the citations point at the evidence, and whether
the model says "I don't know" for questions the speeches don't answer. It also scores 10 two-turn
conversations where the second question is a follow-up. See [`eval/README.md`](eval/README.md) and the
[table at the top](#results-at-a-glance).

## Possible Extensions

- Save the index to disk so uploaded files survive an app restart
- OCR for scanned PDFs
