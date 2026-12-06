"""Offline tests for rag_chat: fake LLM and fake embeddings, no API keys or downloads."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_chat import RAGChat, is_dont_know, load_file, parse_citations, split_documents  # noqa: E402
from rag_retrieval import RetrievalConfig, load_and_split  # noqa: E402

SPEECHES = [ROOT / f"data/{y}_state_of_the_union.txt" for y in (2022, 2023, 2024)]


class RecordingLLM(FakeListChatModel):
    """FakeListChatModel that remembers the prompts it was sent."""

    calls: list = []

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(messages)
        return super().invoke(messages, *args, **kwargs)


def make_chat(responses, files=SPEECHES):
    llm = RecordingLLM(responses=responses, calls=[])
    chat = RAGChat(llm, DeterministicFakeEmbedding(size=64), RetrievalConfig(mode="hybrid", k=3))
    chat.add_files(files)
    return chat, llm


def test_parse_citations():
    assert parse_citations("A [2]. B [1][3]. C [2, 1] and [9].", 3) == [2, 1, 3]
    assert parse_citations("no citations", 3) == []


def test_is_dont_know():
    assert is_dont_know("I don't know based on the provided documents.")
    assert not is_dont_know("Sweden joined NATO [1].")


def test_txt_chunks_match_retrieval_eval():
    for path in SPEECHES:
        mine = split_documents(load_file(path))
        theirs = load_and_split(str(path))
        assert [d.page_content for d in mine] == [d.page_content for d in theirs]


def test_answer_has_numbered_sources_and_citations():
    chat, llm = make_chat(["Sweden officially joined NATO [1]."])
    a = chat.ask("Which country officially joined NATO?")
    assert a.cited == [1]
    assert len(a.sources) == 3
    assert a.cited_sources[0].source.endswith("_state_of_the_union.txt")
    system_prompt = llm.calls[0][0].content
    assert "[1] (from " in system_prompt and "Sweden officially joined NATO" in system_prompt


def test_follow_up_is_rewritten_before_retrieval():
    chat, llm = make_chat([
        "What did the president say about NATO in the 2023 State of the Union?",  # condense
        "He said NATO is stronger [1].",  # answer
    ])
    history = [
        {"role": "user", "content": "What did the president say about NATO in 2024?"},
        {"role": "assistant", "content": "Sweden joined NATO [1]."},
    ]
    a = chat.ask("what about 2023?", history)
    assert a.standalone_question.endswith("2023 State of the Union?")
    # "2023" in the rewritten question focuses retrieval on the 2023 speech: k-1
    # passages from it, and the last slot for the best passage from anywhere.
    assert len(a.sources) == 3
    assert {s.source for s in a.sources[:2]} == {"2023_state_of_the_union.txt"}
    # The condense call saw the conversation; the answer call got the standalone question.
    assert "NATO in 2024" in llm.calls[0][1].content
    assert llm.calls[1][-1].content == a.standalone_question


def test_no_history_means_no_rewrite_call():
    chat, llm = make_chat(["Answer [1]."])
    chat.ask("Who is Latorya Beasley?")
    assert len(llm.calls) == 1


def test_focus_sources():
    chat, _ = make_chat([])
    assert chat.focus_sources("what about 2022 and 2024?") == [
        "2022_state_of_the_union.txt", "2024_state_of_the_union.txt"]
    assert chat.focus_sources("what did he say about the state of the union?") == []


def test_empty_collection_says_dont_know():
    chat, llm = make_chat([], files=[])
    assert chat.ask("anything?").dont_know
    assert llm.calls == []


def test_streamed_answer_matches_ask():
    chat, llm = make_chat(["Sweden officially joined NATO [1]."])
    stream = chat.ask_stream("Which country officially joined NATO?")
    assert len(stream.sources) == 3  # search is done before the first word arrives
    assert stream.result is None
    pieces = list(stream)
    assert len(pieces) > 1  # it really arrives in pieces
    assert "".join(pieces) == "Sweden officially joined NATO [1]."
    assert stream.result.answer == "Sweden officially joined NATO [1]."
    assert stream.result.cited == [1]


def test_streamed_answer_with_no_documents():
    chat, llm = make_chat([], files=[])
    stream = chat.ask_stream("anything?")
    assert "".join(stream) == stream.result.answer
    assert stream.result.dont_know


def test_llm_provider_switch(monkeypatch):
    from rag_chat import get_llm, llm_label

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    llm = get_llm()
    assert type(llm).__name__ == "ChatOllama" and llm.model == "qwen2.5:3b"
    assert "Ollama" in llm_label()

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = get_llm(api_key="sk-visitor")
    assert type(llm).__name__ == "ChatOpenAI"
    assert llm.openai_api_key.get_secret_value() == "sk-visitor"

    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError):
        get_llm()


def test_pick_ollama_model(monkeypatch):
    from rag_chat import pick_ollama_model

    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert pick_ollama_model(["llama3.2:latest", "qwen3:4b"]) == "llama3.2"
    assert pick_ollama_model(["qwen3:4b"]) == "qwen3:4b"  # not set: use what you have
    assert pick_ollama_model([]) is None
    monkeypatch.setenv("OLLAMA_MODEL", "mistral")
    assert pick_ollama_model(["qwen3:4b"]) is None  # asked for one you don't have


def test_search_once_answer_with_two_models():
    chat, main = make_chat(["main [1]."])
    other = FakeListChatModel(responses=["other [2]."])
    found = chat.search("Which country joined NATO?")
    a = chat.stream_answer(found)
    b = chat.stream_answer(found, other)
    assert "".join(a) == "main [1]." and "".join(b) == "other [2]."
    assert a.result.sources is b.result.sources  # same passages for both
    assert (a.result.cited, b.result.cited) == ([1], [2])
