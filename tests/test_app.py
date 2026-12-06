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


def _compare_app(monkeypatch, ollama, llm_provider=None, **env):
    """App with fake models; ``ollama`` is what ollama_models() returns (None = not running)."""
    import rag_chat
    import rag_retrieval

    for name in ("REQUIRE_OWN_KEY", "APP_PASSWORD", "MAX_QUESTIONS", "LLM_PROVIDER",
                 "OLLAMA_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-owner")
    if llm_provider:
        monkeypatch.setenv("LLM_PROVIDER", llm_provider)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    made = []

    def fake_llm(model=None, *a, provider=None, **k):
        made.append((provider, model))
        name = "local" if (provider or llm_provider) == "ollama" else "openai"
        return FakeListChatModel(responses=[f"{name} answer [1].", f"{name} again [2]."])

    monkeypatch.setattr(rag_chat, "get_llm", fake_llm)
    monkeypatch.setattr(rag_chat, "ollama_models", lambda *a, **k: ollama)
    monkeypatch.setattr(rag_retrieval, "get_embeddings",
                        lambda *a, **k: DeterministicFakeEmbedding(size=64))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.sidebar.toggle[0].set_value(True).run()
    assert not at.exception
    return at, made


def test_compare_shows_both_answers_side_by_side(monkeypatch):
    at, made = _compare_app(monkeypatch, ollama=["qwen3:4b-instruct"])
    at.chat_input[0].set_value("Which country joined NATO?").run()
    assert not at.exception
    reply = at.chat_message[1]
    texts = [m.value for m in reply.markdown]
    assert "openai answer [1]." in texts and "local answer [1]." in texts
    assert ("ollama", "qwen3:4b-instruct") in made  # first downloaded model is picked
    assert len(reply.expander) == 1  # one shared list of sources (searched once)
    assert reply.caption[0].value.startswith("Sources used: [1]")
    # Follow-ups use the main (OpenAI) answer as the conversation so far.
    assert at.session_state.messages[1]["content"] == "openai answer [1]."


def test_compare_without_ollama_shows_a_friendly_note(monkeypatch):
    at, _ = _compare_app(monkeypatch, ollama=None)  # e.g. on Streamlit Cloud
    at.chat_input[0].set_value("Which country joined NATO?").run()
    assert not at.exception and not at.error
    reply = at.chat_message[1]
    assert "openai answer [1]." in [m.value for m in reply.markdown]
    assert "only works on your own computer" in reply.info[0].value
    at.chat_input[0].set_value("And Finland?").run()  # history still renders fine
    assert not at.exception


def test_compare_missing_ollama_model_says_how_to_get_it(monkeypatch):
    at, _ = _compare_app(monkeypatch, ollama=["qwen3:4b"], OLLAMA_MODEL="llama3.2")
    at.chat_input[0].set_value("Which country joined NATO?").run()
    assert "ollama pull llama3.2" in at.chat_message[1].info[0].value


def test_compare_from_the_free_app_uses_openai_as_the_other_side(monkeypatch):
    at, made = _compare_app(monkeypatch, ollama=["qwen3:4b"], llm_provider="ollama")
    at.chat_input[0].set_value("Which country joined NATO?").run()
    assert not at.exception
    texts = [m.value for m in at.chat_message[1].markdown]
    assert "local answer [1]." in texts and "openai answer [1]." in texts
    assert ("openai", None) in made
