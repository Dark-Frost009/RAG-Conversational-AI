"""Web chat UI for the RAG pipeline.

Run from the repo folder:   streamlit run app.py
(on Windows you can also double-click run_app.bat)

Settings (environment variables or a .env file, see env.example):
  LLM_PROVIDER=ollama   use a free local model through Ollama instead of OpenAI
  REQUIRE_OWN_KEY=1     visitors must paste their own OpenAI key (for a public link)
  APP_PASSWORD=...      ...or type this password to use the server's key instead
                        (setting a password also turns on the key/password screen)
  MAX_QUESTIONS=20      questions per browser tab on the server's key (0 = no limit)
"""

from __future__ import annotations

import hmac
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

# Chroma needs SQLite 3.35+. Some Linux hosts (Streamlit Community Cloud runs Debian 11)
# ship an older one, so swap in the bundled pysqlite3 there.
if sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass

from rag_chat import (
    SUPPORTED_EXTENSIONS,
    RAGChat,
    get_llm,
    llm_label,
    llm_provider,
    ollama_models,
    pick_ollama_model,
)
from rag_retrieval import RetrievalConfig, get_embeddings

ROOT = Path(__file__).resolve().parent
SPEECHES = sorted((ROOT / "data").glob("*_state_of_the_union.txt"))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

st.set_page_config(page_title="Ask your documents", page_icon="💬", layout="wide")


def _env_on(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


ss = st.session_state
PROVIDER = llm_provider()
SERVER_KEY = os.getenv("OPENAI_API_KEY", "").strip()
REQUIRE_OWN_KEY = _env_on("REQUIRE_OWN_KEY")
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
MAX_QUESTIONS = int(os.getenv("MAX_QUESTIONS", "20" if APP_PASSWORD else "0") or 0)


# --------------------------------------------------------------------------- #
# API key
#
# Each browser tab keeps its own key in session_state. Nothing is written to
# os.environ, so on a public server one visitor's key is never used for another.
# --------------------------------------------------------------------------- #
if PROVIDER == "ollama":
    ss.setdefault("api_key", "")
    ss.setdefault("on_server_key", False)
elif "api_key" not in ss:
    if SERVER_KEY and not REQUIRE_OWN_KEY and not APP_PASSWORD:
        ss.api_key, ss.on_server_key = SERVER_KEY, False  # your own computer: just use it
    else:
        st.title("💬 Ask your documents")
        st.write("This app answers questions about the US State of the Union speeches "
                 "(2022 to 2024) and any files you add, with sources for every answer.")
        st.info("To use it, paste your own OpenAI API key. You can make one at "
                "https://platform.openai.com/api-keys")
        key = st.text_input("Your OpenAI API key (it starts with sk-)", type="password")
        st.caption("Your key stays in this browser tab only. It is not saved anywhere and "
                   "nobody else can use it.")
        password = ""
        if APP_PASSWORD and SERVER_KEY:
            password = st.text_input("...or type the demo password if you were given one",
                                     type="password")
        if key.strip():
            ss.api_key, ss.on_server_key = key.strip(), False
            st.rerun()
        if password:
            if hmac.compare_digest(password.encode(), APP_PASSWORD.encode()):
                ss.api_key, ss.on_server_key = SERVER_KEY, True
                st.rerun()
            st.error("That password is not right.")
        st.stop()


# --------------------------------------------------------------------------- #
# Engine (one per browser tab)
# --------------------------------------------------------------------------- #
def new_engine(use_reranker: bool) -> RAGChat:
    config = RetrievalConfig(mode="hybrid", k=4, use_reranker=use_reranker)
    if PROVIDER == "ollama":  # fully local and free: no OpenAI calls at all
        embeddings = get_embeddings(os.getenv("EMBEDDINGS_PROVIDER", "huggingface"))
    else:
        embeddings = get_embeddings(os.getenv("EMBEDDINGS_PROVIDER", "openai"),
                                    api_key=ss.api_key)
    return RAGChat(get_llm(api_key=ss.api_key or None), embeddings, config)


# --------------------------------------------------------------------------- #
# Compare mode: two AIs answer side by side, from the same search results.
# --------------------------------------------------------------------------- #
# OpenAI models offered for comparing (needs an OpenAI key). The first is the
# cheap model the app uses by default, the others are newer ones.
COMPARE_MODELS = [m.strip() for m in os.getenv(
    "COMPARE_MODELS", "gpt-4o-mini,gpt-6-luna,gpt-6.2-sol").split(",") if m.strip()]


def compare_openai_key() -> str:
    """The OpenAI key compare mode may use in this tab ("" = none)."""
    if PROVIDER == "openai":
        return ss.api_key  # the visitor's own key (or the server's, on your own computer)
    if SERVER_KEY and not REQUIRE_OWN_KEY and not APP_PASSWORD:
        return SERVER_KEY  # free app on your own computer, with your key set
    return ""


def ai_label(provider: str, model: str) -> str:
    return f"{model} (free, on this computer)" if provider == "ollama" else f"{model} (OpenAI)"


def compare_choices() -> dict[str, tuple[str, str]]:
    """Every AI this tab can compare: {label: (provider, model)}, the app's own model first.

    OpenAI models need a key. Local models are offered only when the Ollama app is
    running (checked once per tab), so on a website without Ollama they never show up.
    """
    if "ollama_installed" not in ss:
        ss.ollama_installed = ollama_models(timeout=1.0) or []
    openai = [("openai", m) for m in COMPARE_MODELS] if compare_openai_key() else []
    local = [("ollama", m) for m in ss.ollama_installed]
    if PROVIDER == "ollama":
        main = ("ollama", pick_ollama_model(ss.ollama_installed)
                or os.getenv("OLLAMA_MODEL", "llama3.2"))
        rest = local + openai
    else:
        main = ("openai", os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
        rest = openai + local
    choices = {ai_label(*main): main}
    for option in rest:
        choices.setdefault(ai_label(*option), option)
    return choices


def build_llm(provider: str, model: str):
    if provider == "ollama":
        return get_llm(model, provider="ollama")
    return get_llm(model, provider="openai", api_key=compare_openai_key())


ss.setdefault("messages", [])  # {"role", "content", "sources", "searched"}
ss.setdefault("uploaded", set())  # (name, size) already indexed
ss.setdefault("asked", 0)  # questions asked in this tab (for MAX_QUESTIONS)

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

    st.caption(f"🤖 Model: {llm_label()}")
    choices = compare_choices()
    compare = False
    if len(choices) >= 2:  # nothing to compare? then no switch at all
        compare = st.toggle(
            "⚖️ Compare two AIs side by side", value=False,
            help="Every question is answered by two AIs next to each other, from the same "
                 "sources, so you can see which one you like better. Each answer is a "
                 "separate AI call (on OpenAI that costs a little for each).")
    if compare:
        labels = list(choices)
        main_provider = choices[labels[0]][0]
        right = next((i for i, l in enumerate(labels) if choices[l][0] != main_provider), 1)
        left_ai = st.selectbox("Left answer", labels, index=0)
        right_ai = st.selectbox("Right answer", labels, index=right)
        if left_ai == right_ai:
            st.caption("Pick two different AIs to compare them.")
            compare = False
    if MAX_QUESTIONS and ss.on_server_key:
        st.caption(f"Demo questions left in this session: {max(MAX_QUESTIONS - ss.asked, 0)}")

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


def explain_error(e: Exception, provider: str = PROVIDER) -> str:
    text = str(e).lower()
    if provider == "openai" and "model" in text and any(
            w in text for w in ("404", "not found", "does not exist")):
        return (f"OpenAI says this model isn't available for your key: {e}\n\n"
                f"Pick another model in the sidebar.")
    if provider == "ollama":
        return (f"Something went wrong talking to Ollama: {e}\n\nIs the Ollama app running, "
                f"and did you download the model? In a terminal: ollama pull "
                f"{os.getenv('OLLAMA_MODEL', 'llama3.2')}")
    return f"Something went wrong talking to OpenAI: {e}"


def cites_caption(side: dict) -> str:
    cited = ", ".join(f"[{n}]" for n in side.get("cited", [])) or "none"
    return f"Sources used: {cited} · took {side['seconds']:.1f} s"


def show_compare(msg: dict) -> None:
    for col, side in zip(st.columns(2), msg["compare"]):
        with col:
            st.markdown(f"**{side['label']}**")
            if side.get("note"):
                st.info(side["note"])
            else:
                st.markdown(side["content"])
                st.caption(cites_caption(side))


for msg in ss.messages:
    with st.chat_message(msg["role"]):
        if msg.get("compare"):
            show_compare(msg)
        else:
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg)

limit_reached = bool(MAX_QUESTIONS and ss.on_server_key and ss.asked >= MAX_QUESTIONS)
if limit_reached:
    st.warning("You have used all the demo questions for this session. Thanks for trying it! "
               "To keep going, reload the page and paste your own OpenAI key.")
question = st.chat_input("Ask a question about your documents", disabled=limit_reached)
if question and not limit_reached:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    ss.asked += 2 if compare else 1  # compare makes two AI calls
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                found = engine.search(question, history)  # searched once, shared by both AIs
            if compare:
                sides = [(choices[label], label, choices[label][0])
                         for label in (left_ai, right_ai)]
                cols = st.columns(2)
            else:
                sides, cols = [(None, llm_label(), PROVIDER)], [st.container()]
            results = []
            for col, (ai, label, provider) in zip(cols, sides):  # ai: (provider, model)
                with col:
                    if compare:
                        st.markdown(f"**{label}**")
                    started = time.perf_counter()
                    try:
                        stream = engine.stream_answer(found, build_llm(*ai) if ai else None)
                        st.write_stream(piece for piece in stream)  # words appear as written
                    except Exception as e:
                        if not compare:
                            raise
                        note = explain_error(e, provider)  # one side failed: say why there
                        st.warning(note)
                        results.append({"label": label, "note": note})
                        continue
                    side = {"label": label, "content": stream.result.answer,
                            "cited": stream.result.cited,
                            "seconds": time.perf_counter() - started}
                    if compare:
                        st.caption(cites_caption(side))
                    results.append(side)
            answered = [side for side in results if "content" in side]
            if not answered:
                raise RuntimeError(results[0]["note"])
        except Exception as e:  # show API problems (bad key, no credit) in plain words
            ss.messages.pop()
            st.error(str(e) if compare else explain_error(e))
            st.stop()
        cited = {n for side in results for n in side.get("cited", [])}
        msg = {
            "role": "assistant", "content": answered[0]["content"], "asked": question,
            "searched": found.standalone_question,
            "sources": [{"number": s.number, "label": s.label, "text": s.text,
                         "cited": s.number in cited} for s in found.sources],
        }
        if compare:
            msg["compare"] = results
        show_sources(msg)
    ss.messages.append(msg)
    if MAX_QUESTIONS and ss.on_server_key and ss.asked >= MAX_QUESTIONS:
        st.rerun()  # show the "no questions left" note right away
