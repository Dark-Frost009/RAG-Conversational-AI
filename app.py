"""Web chat UI for the RAG pipeline.

Run from the repo folder:   streamlit run app.py
(on Windows you can also double-click run_app.bat)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from rag_chat import SUPPORTED_EXTENSIONS, RAGChat, get_llm
from rag_retrieval import RetrievalConfig, get_embeddings

ROOT = Path(__file__).resolve().parent
SPEECHES = sorted((ROOT / "data").glob("*_state_of_the_union.txt"))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

st.set_page_config(page_title="Ask your documents", page_icon="💬", layout="wide")


# --------------------------------------------------------------------------- #
# API key
# --------------------------------------------------------------------------- #
if not os.getenv("OPENAI_API_KEY"):
    st.title("💬 Ask your documents")
    st.warning("I need an OpenAI API key to answer questions.")
    key = st.text_input("Paste your OpenAI API key (it starts with sk-)", type="password")
    st.caption("It is only kept while this page is open. To skip this step next time, "
               "put it in a file called .env (see env.example).")
    if key:
        os.environ["OPENAI_API_KEY"] = key.strip()
        st.rerun()
    st.stop()


# --------------------------------------------------------------------------- #
# Engine (one per browser tab)
# --------------------------------------------------------------------------- #
def new_engine(use_reranker: bool) -> RAGChat:
    config = RetrievalConfig(mode="hybrid", k=4, use_reranker=use_reranker)
    return RAGChat(get_llm(), get_embeddings("openai"), config)


ss = st.session_state
ss.setdefault("messages", [])  # {"role", "content", "sources", "searched"}
ss.setdefault("uploaded", set())  # (name, size) already indexed

with st.sidebar:
    st.header("📚 Documents")
    include_speeches = st.checkbox("Include the State of the Union speeches (2022 to 2024)",
                                   value=True)
    use_reranker = st.checkbox(
        "Better ranking (cross-encoder reranker)", value=False,
        help="More accurate, but downloads a small model the first time and is a bit slower.")

if "engine" not in ss or ss.get("reranker") != use_reranker:
    with st.spinner("Getting ready..."):
        ss.engine = new_engine(use_reranker)
        ss.reranker = use_reranker
        ss.uploaded = set()
        ss.pop("speeches_loaded", None)
engine: RAGChat = ss.engine

if include_speeches and not ss.get("speeches_loaded"):
    with st.spinner("Reading the State of the Union speeches..."):
        engine.add_files(SPEECHES)
    ss.speeches_loaded = True
elif not include_speeches and ss.get("speeches_loaded"):
    for path in SPEECHES:
        engine.remove_source(path.name)
    ss.speeches_loaded = False

with st.sidebar:
    files = st.file_uploader(
        "Add your own files", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
        help="PDF, text (.txt) or Markdown (.md). Scanned PDFs without real text won't work.")
    for f in files or []:
        if (f.name, f.size) in ss.uploaded:
            continue
        with st.spinner(f"Reading {f.name}..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix) as tmp:
                tmp.write(f.getvalue())
            try:
                n = engine.add_file(tmp.name, name=f.name)
                st.success(f"Added {f.name} ({n} pieces)")
            except ValueError as e:
                st.error(str(e))
            finally:
                os.unlink(tmp.name)
        ss.uploaded.add((f.name, f.size))

    st.subheader("Searching in")
    if engine.source_names:
        for name in engine.source_names:
            st.markdown(f"- {name}")
    else:
        st.info("No documents yet. Tick the box above or add a file.")

    if st.button("🧹 Start a new conversation"):
        ss.messages = []
        st.rerun()


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #
st.title("💬 Ask your documents")
st.caption("Answers come only from your documents. Numbers like [1] point to the sources "
           "under each answer. Follow-up questions like \"what about 2023?\" work too.")


def show_sources(msg: dict) -> None:
    sources = msg.get("sources") or []
    if msg.get("searched") and msg["searched"] != msg.get("asked"):
        st.caption(f"🔎 Searched for: {msg['searched']}")
    if not sources:
        return
    cited = [s for s in sources if s["cited"]]
    with st.expander(f"📄 Sources ({len(cited)} cited, {len(sources)} read)"):
        for s in sources:
            mark = "✅" if s["cited"] else "▫️"
            st.markdown(f"{mark} **[{s['number']}] {s['label']}**")
            st.text(s["text"][:1200])


for msg in ss.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg)

question = st.chat_input("Ask a question about your documents")
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                a = engine.ask(question, history)
            except Exception as e:  # show API problems (bad key, no credit) in plain words
                st.error(f"Something went wrong talking to OpenAI: {e}")
                st.stop()
        msg = {
            "role": "assistant", "content": a.answer, "asked": question,
            "searched": a.standalone_question,
            "sources": [{"number": s.number, "label": s.label, "text": s.text,
                         "cited": s.number in a.cited} for s in a.sources],
        }
        st.markdown(a.answer)
        show_sources(msg)
    ss.messages.append(msg)
