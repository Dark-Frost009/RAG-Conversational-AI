"""Offline tests for eval/answer_eval.py with a fake answering model and a fake judge."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.answer_eval import System, load_cases, parse_json, run_case, summarize  # noqa: E402
from rag_chat import RAGChat  # noqa: E402
from rag_retrieval import RetrievalConfig  # noqa: E402


def make_system(answers, memory=True):
    chat = RAGChat(FakeListChatModel(responses=answers), DeterministicFakeEmbedding(size=64),
                   RetrievalConfig(mode="hybrid", k=3))
    chat.add_file(ROOT / "data/2024_state_of_the_union.txt")
    return System("test", chat, memory)


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"verdict": "correct"}\n```') == {"verdict": "correct"}


def test_single_turn_case_is_graded():
    system = make_system(["Sweden officially joined NATO [1]."])
    judge = FakeListChatModel(responses=[
        '{"verdict": "correct", "reason": "names Sweden"}',
        '{"claims": [{"claim": "Sweden joined NATO", "supported": true},'
        ' {"claim": "It happened in 1990", "supported": false}]}',
    ])
    case = {"kind": "single-turn", "id": "h001", "turns": [
        {"question": "Which country officially joined NATO?",
         "evidence": "Sweden officially joined NATO"}]}
    row = run_case(system, judge, case)
    assert row["correct"] == 1.0 and row["faithful"] == 0.5
    assert row["context_has"] and row["cites_evidence"] == (1 in row["cited"])
    assert row["unsupported"] == ["It happened in 1990"]


def test_refusals_score_zero_without_calling_the_judge():
    system = make_system(["I don't know based on the provided documents."])
    judge = FakeListChatModel(responses=["should not be used"])
    row = run_case(system, judge, {"kind": "single-turn", "id": "x", "turns": [
        {"question": "q?", "evidence": "Sweden officially joined NATO"}]})
    assert row["correct"] == 0.0 and row["dont_know"] and row["faithful"] is None
    un = run_case(system, judge, {"kind": "unanswerable", "id": "u", "turns": [
        {"question": "What is Event-Horizon?"}]})
    assert un["correct_refusal"]
    assert summarize([un])["correct refusal"] == 1.0


def test_follow_up_uses_history_only_with_memory():
    case = {"kind": "follow-up", "id": "c08", "turns": [
        {"question": "Which country joined NATO in 2024?", "evidence": "Sweden officially joined NATO"},
        {"question": "Which country joined the year before?",
         "evidence": "We welcomed Finland to the Alliance last year"}]}
    judge = FakeListChatModel(responses=['{"verdict": "correct"}', '{"claims": []}'])
    with_mem = make_system(["Sweden [1].", "Which country joined NATO the year before 2024?",
                            "Finland [1]."])
    assert run_case(with_mem, judge, case)["searched"] == (
        "Which country joined NATO the year before 2024?")
    no_mem = make_system(["Sweden [1].", "Finland [1]."], memory=False)
    assert run_case(no_mem, judge, case)["searched"] == "Which country joined the year before?"


def test_extra_cases_load_and_evidence_exists():
    sources, cases = load_cases(ROOT / "eval/eval_set_hard.json",
                                ROOT / "eval/answer_eval_extra.json", limit=20)
    kinds = [c["kind"] for c in cases]
    assert kinds.count("single-turn") == 20 and kinds.count("follow-up") == 10
    assert kinds.count("unanswerable") == 12
    text = "\n".join((ROOT / s).read_text(encoding="utf-8") for s in sources)
    for c in cases:
        for t in c["turns"]:
            if "evidence" in t:
                assert t["evidence"] in text, t
