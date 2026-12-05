"""Smoke test for the Streamlit app with fake models (no API key or network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture
def app(monkeypatch):
    import rag_chat
    import rag_retrieval

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    llm = FakeListChatModel(responses=[
        "Sweden officially joined NATO [1].",
        "What did the president say about NATO in the 2023 State of the Union?",
        "NATO is stronger than ever [2].",
    ])
    monkeypatch.setattr(rag_chat, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(rag_retrieval, "get_embeddings",
                        lambda *a, **k: DeterministicFakeEmbedding(size=64))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    return at


def test_chat_round_trip_with_follow_up(app):
    assert not app.exception
    assert [m.value for m in app.sidebar.markdown if m.value.startswith("- ")] == [
        f"- {y}_state_of_the_union.txt" for y in (2022, 2023, 2024)]

    app.chat_input[0].set_value("Which country joined NATO?").run()
    assert not app.exception
    assert app.chat_message[1].markdown[0].value == "Sweden officially joined NATO [1]."

    app.chat_input[0].set_value("what about 2023?").run()
    assert not app.exception
    last = app.chat_message[3]
    assert last.markdown[0].value == "NATO is stronger than ever [2]."
    assert "2023 State of the Union" in last.caption[0].value  # shows the rewritten search
    assert "2023_state_of_the_union.txt" in last.expander[0].markdown[0].value


def test_unticking_speeches_empties_the_collection(app):
    app.sidebar.checkbox[0].uncheck().run()
    assert not app.exception
    assert app.session_state.engine.source_names == []


def _start(monkeypatch, responses=("Sweden officially joined NATO [1].",), **env):
    import rag_chat
    import rag_retrieval

    for name in ("OPENAI_API_KEY", "REQUIRE_OWN_KEY", "APP_PASSWORD", "MAX_QUESTIONS",
                 "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    keys_used = []

    def fake_llm(*a, api_key=None, **k):
        keys_used.append(api_key)
        return FakeListChatModel(responses=list(responses))

    monkeypatch.setattr(rag_chat, "get_llm", fake_llm)
    monkeypatch.setattr(rag_retrieval, "get_embeddings",
                        lambda *a, **k: DeterministicFakeEmbedding(size=64))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    return at, keys_used


def test_public_mode_asks_each_visitor_for_their_own_key(monkeypatch):
    import os

    at, keys = _start(monkeypatch, OPENAI_API_KEY="sk-owner", REQUIRE_OWN_KEY="1")
    assert not at.exception
    assert not at.chat_input  # gate first, no chat yet
    assert len(at.text_input) == 1  # no password box unless APP_PASSWORD is set
    at.text_input[0].input("sk-visitor").run()
    assert not at.exception
    assert keys == ["sk-visitor"]
    assert os.environ["OPENAI_API_KEY"] == "sk-owner"  # never overwritten
    at.chat_input[0].set_value("Which country joined NATO?").run()
    assert at.chat_message[1].markdown[0].value == "Sweden officially joined NATO [1]."


def test_demo_password_uses_server_key_with_a_question_limit(monkeypatch):
    at, keys = _start(monkeypatch, responses=["A [1].", "B [1]."], OPENAI_API_KEY="sk-owner",
                      APP_PASSWORD="letmein", MAX_QUESTIONS="1")  # password alone = gate on
    at.text_input[1].input("wrong").run()
    assert at.error and not at.chat_input
    at.text_input[1].input("letmein").run()
    assert not at.exception
    assert keys == ["sk-owner"]
    at.chat_input[0].set_value("Which country joined NATO?").run()
    assert not at.exception
    assert at.chat_input[0].disabled  # limit of 1 reached
    assert "used all the demo questions" in at.warning[0].value


def test_ollama_needs_no_key(monkeypatch):
    at, keys = _start(monkeypatch, LLM_PROVIDER="ollama")
    assert not at.exception
    assert at.chat_input  # straight to the chat
    assert keys == [None]


def test_no_server_key_means_visitors_bring_their_own(monkeypatch):
    at, keys = _start(monkeypatch)  # e.g. deployed without adding any secret
    assert not at.chat_input and len(at.text_input) == 1
