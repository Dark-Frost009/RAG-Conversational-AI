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
