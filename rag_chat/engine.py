"""Conversational RAG: numbered citations and history-aware (follow-up) retrieval.

    chat = RAGChat(llm=get_llm(), embeddings=get_embeddings("openai"))
    chat.add_files(["data/2023_state_of_the_union.txt", "data/2024_state_of_the_union.txt"])
    history = []
    a = chat.ask("What did the president say about NATO in 2024?", history)
    history += [{"role": "user", "content": a.question}, {"role": "assistant", "content": a.answer}]
    a = chat.ask("What about 2023?", history)   # rewritten to a standalone question first
    print(a.answer)                           # "... [1][2]"
    for s in a.cited_sources: print(s.label, s.text[:80])
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever

from rag_retrieval import (
    CHUNK_ID,
    RetrievalConfig,
    bm25_tokenize,
    build_cross_encoder,
    build_retriever,
)

from .documents import load_file, split_documents

DONT_KNOW = "I don't know based on the provided documents."

CONDENSE_PROMPT = """You rewrite follow-up questions for a search engine.
Given the conversation so far and a follow-up question, rewrite the follow-up as a
single standalone question that makes sense without the conversation: resolve words
like "it", "that", "he", "what about ..." using the conversation. Keep names, years,
numbers and document names. Keep relative times relative but say what they are
relative to ("the year before" -> "the year before the 2024 speech"), rather than
guessing a date. Do not add topics or details the user did not ask about. If the
follow-up starts a new topic, or is already standalone, return it unchanged.
Do NOT answer the question. Reply with the rewritten question only."""

ANSWER_PROMPT = """You answer questions using ONLY the numbered context passages below.
They are excerpts from the user's documents (for speeches, "I" is the speaker).

Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- After each sentence that uses a passage, cite it with its number in square brackets,
  for example [1] or [2][3].
- Questions may be worded differently from the passages: if a passage says what is
  asked in other words, answer from it.
- Each passage says which document it is from. If the question is about a specific
  document (for example a year), use only passages from that document.
- If the passages answer only part of the question, give that part.
- For a yes/no question, answer yes or no and say what the passages state.
- Only if no passage is relevant to the question, reply exactly: "{dont_know}"
- Be concise.

Context:
{context}"""


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class Source:
    """One context passage that was shown to the LLM, numbered as in the prompt."""

    number: int
    source: str
    text: str
    chunk_id: int | None = None
    page: int | None = None

    @property
    def label(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source


@dataclass
class ChatAnswer:
    answer: str
    question: str  # what the user typed
    standalone_question: str  # what was actually searched (after rewriting)
    sources: list[Source] = field(default_factory=list)  # every passage given to the LLM
    cited: list[int] = field(default_factory=list)  # passage numbers the answer cites

    @property
    def cited_sources(self) -> list[Source]:
        by_number = {s.number: s for s in self.sources}
        return [by_number[n] for n in self.cited if n in by_number]

    @property
    def dont_know(self) -> bool:
        return is_dont_know(self.answer)


_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def parse_citations(text: str, n_sources: int) -> list[int]:
    """Passage numbers cited as [1], [2][3] or [1, 2], in order of first use."""
    seen: list[int] = []
    for group in _CITATION_RE.findall(text):
        for num in group.split(","):
            n = int(num)
            if 1 <= n <= n_sources and n not in seen:
                seen.append(n)
    return seen


_DONT_KNOW_RE = re.compile(
    r"\b(i don'?t know|i do not know|not (?:mentioned|stated|provided|covered|contain)"
    r"|no information|does not (?:mention|say|contain|provide))\b",
    re.IGNORECASE,
)


def is_dont_know(text: str) -> bool:
    """True when the answer is a refusal rather than an answer (short and says so)."""
    return bool(_DONT_KNOW_RE.search(text)) and len(text) < 300


def llm_provider() -> str:
    """Which chat model to use: "openai" (default) or "ollama" (free, on your computer). [LLM_PROVIDER]"""
    return os.getenv("LLM_PROVIDER", "openai").strip().lower()


def llm_label(provider: str | None = None) -> str:
    """Human-readable name of the chat model, e.g. "gpt-4o-mini (OpenAI)"."""
    provider = provider or llm_provider()
    if provider == "ollama":
        return f"{os.getenv('OLLAMA_MODEL', 'llama3.2')} (Ollama, free, runs on this computer)"
    return f"{os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')} (OpenAI)"


def get_llm(model: str | None = None, temperature: float = 0.0, *,
            provider: str | None = None, api_key: str | None = None) -> BaseChatModel:
    """The chat model.

    OpenAI (default): ``OPENAI_CHAT_MODEL``, default gpt-4o-mini. ``api_key`` overrides
    the OPENAI_API_KEY environment variable (the web app passes each visitor's own key).
    Ollama (``LLM_PROVIDER=ollama``): ``OLLAMA_MODEL``, default llama3.2, served by the
    Ollama app at ``OLLAMA_BASE_URL`` (default http://localhost:11434). No key needed.
    """
    provider = (provider or llm_provider()).lower()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model or os.getenv("OLLAMA_MODEL", "llama3.2"),
            temperature=temperature,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if provider != "openai":
        raise ValueError(f"LLM_PROVIDER must be 'openai' or 'ollama', got {provider!r}")
    from langchain_openai import ChatOpenAI

    kwargs: dict[str, Any] = {"api_key": api_key} if api_key else {}
    return ChatOpenAI(
        model=model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
        temperature=temperature,
        **kwargs,
    )


def ollama_models(timeout: float = 2.0) -> list[str] | None:
    """Models downloaded in the Ollama app, or None when Ollama is not running/reachable."""
    import json
    import urllib.request

    url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return [m["name"] for m in json.load(resp).get("models", [])]
    except Exception:
        return None


def pick_ollama_model(installed: list[str]) -> str | None:
    """The Ollama model to use: OLLAMA_MODEL if it is downloaded (default llama3.2),
    otherwise, when OLLAMA_MODEL is not set, the first downloaded model."""
    wanted = os.getenv("OLLAMA_MODEL", "").strip()
    name = wanted or "llama3.2"
    if name in installed or f"{name}:latest" in installed:
        return name
    if not wanted and installed:
        return installed[0]
    return None


def _content(message: Any) -> str:
    return message.content if hasattr(message, "content") else str(message)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class RAGChat:
    """A growing document collection plus a chat interface over it.

    Documents can be added at any time (``add_file`` / ``add_documents``); the
    Chroma store is updated incrementally and the BM25 side is rebuilt, which
    takes milliseconds for a few thousand chunks.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        embeddings: Embeddings,
        config: RetrievalConfig | None = None,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_history_messages: int = 6,
        cross_encoder: Any = None,
        collection_name: str | None = None,
    ) -> None:
        from langchain_chroma import Chroma

        self.llm = llm
        self.config = config or RetrievalConfig()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_history_messages = max_history_messages
        self.chunks: list[Document] = []
        self._next_id = 0
        self._cross_encoder = cross_encoder
        self._retrievers: dict[tuple[str, ...], BaseRetriever] = {}
        self.vector_store = Chroma(
            collection_name=collection_name or f"chat-{uuid.uuid4().hex[:8]}",
            embedding_function=embeddings,
        )

    # ------------------------------------------------------------- documents
    @property
    def source_names(self) -> list[str]:
        return list(dict.fromkeys(c.metadata["source"] for c in self.chunks))

    def add_documents(self, docs: list[Document]) -> int:
        """Chunk, embed and index page-level documents. Returns the number of chunks."""
        chunks = split_documents(docs, self.chunk_size, self.chunk_overlap)
        for chunk in chunks:
            chunk.metadata[CHUNK_ID] = self._next_id
            self._next_id += 1
        if chunks:
            self.vector_store.add_documents(
                chunks, ids=[str(c.metadata[CHUNK_ID]) for c in chunks]
            )
            self.chunks.extend(chunks)
            self._retrievers.clear()
        return len(chunks)

    def add_file(self, path: str | os.PathLike, name: str | None = None) -> int:
        """Index one .txt/.md/.pdf file, replacing any earlier file with the same name."""
        docs = load_file(path, name)
        self.remove_source(docs[0].metadata["source"])
        return self.add_documents(docs)

    def add_files(self, paths: Iterable[str | os.PathLike]) -> int:
        return sum(self.add_file(p) for p in paths)

    def remove_source(self, name: str) -> int:
        gone = [c for c in self.chunks if c.metadata["source"] == name]
        if gone:
            self.vector_store.delete(ids=[str(c.metadata[CHUNK_ID]) for c in gone])
            self.chunks = [c for c in self.chunks if c.metadata["source"] != name]
            self._retrievers.clear()
        return len(gone)

    # ------------------------------------------------------------- retrieval
    def focus_sources(self, question: str) -> list[str]:
        """Sources the question names, e.g. "2023" -> 2023_state_of_the_union.txt.

        A source is picked when the question contains a word from its file name
        that not every source shares. Returns [] (search everything) otherwise.
        """
        names = self.source_names
        if len(names) < 2:
            return []
        name_tokens = {
            n: {t for t in bm25_tokenize(re.sub(r"\.\w+$", "", n).replace("_", " "))
                if len(t) >= 3}
            for n in names
        }
        q_tokens = set(bm25_tokenize(question))
        shared = set.intersection(*name_tokens.values())
        hits = [n for n, toks in name_tokens.items() if (toks - shared) & q_tokens]
        return hits if len(hits) < len(names) else []

    def _retriever(self, sources: list[str]) -> BaseRetriever:
        key = tuple(sorted(sources))
        if key not in self._retrievers:
            if key:
                docs = [c for c in self.chunks if c.metadata["source"] in key]
                where = {"source": {"$in": list(key)}}
            else:
                docs, where = self.chunks, None
            n = self.config.fetch_k if (self.config.use_reranker or self.config.mode ==
                                        "hybrid") else self.config.k
            kwargs: dict[str, Any] = {"k": min(n, len(docs))}
            if where:
                kwargs["filter"] = where
            dense = self.vector_store.as_retriever(search_kwargs=kwargs)
            if self.config.use_reranker and self._cross_encoder is None:
                self._cross_encoder = build_cross_encoder(self.config.reranker_model)
            config = self.config
            if config.fetch_k > len(docs):  # tiny collections: keep k <= fetch_k valid
                config = RetrievalConfig(**{**vars(config), "fetch_k": len(docs),
                                            "k": min(config.k, len(docs))})
            self._retrievers[key] = build_retriever(
                docs, config=config, dense_retriever=dense, cross_encoder=self._cross_encoder
            )
        return self._retrievers[key]

    def retrieve(self, question: str) -> list[Document]:
        """Top-k chunks. When the question names documents (see ``focus_sources``),
        k-1 come from those documents and the last slot goes to the best chunk from
        anywhere, in case the name was a red herring ("joined NATO in 2023" is said
        in the 2024 speech as "last year")."""
        if not self.chunks:
            return []
        k = self.config.k
        everywhere = self._retriever([]).invoke(question)
        focus = self.focus_sources(question)
        if not focus:
            return everywhere[:k]
        focused = self._retriever(focus).invoke(question)[: max(k - 1, 1)]
        ids = {d.metadata[CHUNK_ID] for d in focused}
        extra = [d for d in everywhere if d.metadata[CHUNK_ID] not in ids]
        return (focused + extra)[:k]

    # ------------------------------------------------------------------ chat
    def _history_messages(self, history: list[dict] | None) -> list:
        msgs = []
        for turn in (history or [])[-self.max_history_messages:]:
            cls = HumanMessage if turn["role"] == "user" else AIMessage
            msgs.append(cls(content=turn["content"]))
        return msgs

    def condense_question(self, question: str, history: list[dict] | None) -> str:
        """Rewrite a follow-up into a standalone question (no-op without history)."""
        if not history:
            return question
        convo = "\n".join(
            f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
            for m in self._history_messages(history)
        )
        reply = self.llm.invoke([
            SystemMessage(content=CONDENSE_PROMPT),
            HumanMessage(content=f"Conversation:\n{convo}\n\nFollow-up question: {question}"),
        ])
        rewritten = _content(reply).strip().strip('"').strip()
        return rewritten or question

    def _prepare(self, question: str, history: list[dict] | None):
        """Rewrite, retrieve and build the answer prompt (shared by ask and ask_stream)."""
        standalone = self.condense_question(question, history)
        docs = self.retrieve(standalone)
        sources = [
            Source(number=i, source=d.metadata.get("source", "document"), text=d.page_content,
                   chunk_id=d.metadata.get(CHUNK_ID), page=d.metadata.get("page"))
            for i, d in enumerate(docs, start=1)
        ]
        context = "\n\n".join(f"[{s.number}] (from {s.label})\n{s.text}" for s in sources)
        messages = [
            SystemMessage(content=ANSWER_PROMPT.format(dont_know=DONT_KNOW, context=context)),
            *self._history_messages(history),
            HumanMessage(content=standalone),
        ]
        return standalone, sources, messages

    def ask(self, question: str, history: list[dict] | None = None) -> ChatAnswer:
        """Answer ``question`` given earlier turns ``[{"role", "content"}, ...]``."""
        standalone, sources, messages = self._prepare(question, history)
        if not sources:
            return ChatAnswer(DONT_KNOW, question, standalone)
        answer = _content(self.llm.invoke(messages)).strip()
        return ChatAnswer(answer, question, standalone, sources,
                          parse_citations(answer, len(sources)))

    def ask_stream(self, question: str, history: list[dict] | None = None) -> "StreamingAnswer":
        """Like ``ask``, but the answer arrives piece by piece.

        Iterate over the result to get text chunks as the model writes them; once the
        loop ends, ``result`` holds the finished ``ChatAnswer`` with its citations::

            stream = chat.ask_stream("Who joined NATO?")
            for piece in stream:
                print(piece, end="", flush=True)
            print(stream.result.cited)

        The search (and follow-up rewriting) happens up front, so ``stream.sources``
        and ``stream.standalone_question`` are ready before the first chunk.
        """
        return self.stream_answer(self.search(question, history))

    def search(self, question: str, history: list[dict] | None = None) -> "SearchResult":
        """Rewrite the follow-up and find the passages, without writing an answer yet.

        Pass the result to ``stream_answer`` once per model to compare models on the
        exact same passages (the search runs only once)::

            found = chat.search("Who joined NATO?")
            for llm in (openai_llm, ollama_llm):
                print("".join(chat.stream_answer(found, llm)))
        """
        standalone, sources, messages = self._prepare(question, history)
        return SearchResult(question, standalone, sources, messages)

    def stream_answer(self, found: "SearchResult",
                      llm: BaseChatModel | None = None) -> "StreamingAnswer":
        """Stream an answer to ``found`` with ``llm`` (default: this chat's own model)."""
        return StreamingAnswer(llm or self.llm, found.messages, found.question,
                               found.standalone_question, found.sources)


@dataclass
class SearchResult:
    """What ``RAGChat.search`` found: the passages and the prompt to answer from."""

    question: str
    standalone_question: str
    sources: list[Source]
    messages: list


class StreamingAnswer:
    """Iterable of answer text chunks; ``result`` is the ChatAnswer once it has finished."""

    def __init__(self, llm: BaseChatModel, messages: list, question: str,
                 standalone_question: str, sources: list[Source]) -> None:
        self._llm = llm
        self._messages = messages
        self.question = question
        self.standalone_question = standalone_question
        self.sources = sources
        self.result: ChatAnswer | None = None

    def __iter__(self):
        if not self.sources:
            self.result = ChatAnswer(DONT_KNOW, self.question, self.standalone_question)
            yield DONT_KNOW
            return
        parts: list[str] = []
        for chunk in self._llm.stream(self._messages):
            text = _content(chunk)
            if isinstance(text, list):  # some providers send content blocks
                text = "".join(b.get("text", "") if isinstance(b, dict) else str(b)
                               for b in text)
            if text:
                parts.append(text)
                yield text
        answer = "".join(parts).strip()
        self.result = ChatAnswer(answer, self.question, self.standalone_question,
                                 self.sources, parse_citations(answer, len(self.sources)))
