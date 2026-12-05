"""Answer-quality evaluation: is the final answer correct, grounded and properly cited?

The retrieval eval (evaluate.py) checks whether the right chunk is found. This
script checks what the user actually sees, the answer, on three kinds of case:

* single-turn : the 176 questions of eval_set_hard.json (or eval_set.json)
* follow-up   : 10 two-turn conversations from answer_eval_extra.json, scored on
                the second question ("what about 2023?"), which only makes sense
                with the first one
* unanswerable: 12 questions the speeches do not answer; the right reply is
                "I don't know"

Metrics (per system, per kind of case):

* correct          : an LLM judge compares the answer with the question's evidence
                     quote (an exact sentence from the speech). correct = 1,
                     partial = 0.5, wrong or "I don't know" = 0
* faithful         : the judge splits the answer into claims and checks each one
                     against the passages the answering model was given; share of
                     supported claims (refusals are skipped)
* fully faithful   : share of answers where every claim is supported
* cites evidence   : the answer cites ([n]) a passage that contains the evidence
* context has it   : the evidence was in the passages given to the model (retrieval)
* false refusal    : said "I don't know" although the answer was in the speeches
* correct refusal  : (unanswerable only) said "I don't know"

Usage (from the repo root, needs OPENAI_API_KEY; the reranker downloads a small model):

    python eval/answer_eval.py                      # all cases, about 15 minutes, well under $1
    python eval/answer_eval.py --limit 30           # quick run on 30 single-turn questions
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from rag_chat import ChatAnswer, RAGChat, get_llm  # noqa: E402
from rag_retrieval import RetrievalConfig, get_embeddings  # noqa: E402

CORRECTNESS_PROMPT = """You grade answers from a question-answering system.
You get a question, a REFERENCE quote from the source document that contains the
correct answer, and the system's ANSWER.

Grade the ANSWER:
- "correct": it gives the information the question asks for, consistent with the reference.
  Extra details are fine unless they contradict the reference.
- "partial": it is on the right topic but incomplete or vague about what was asked.
- "incorrect": it is wrong, answers a different question, or says it does not know.

Reply with JSON only: {"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}"""

FAITHFULNESS_PROMPT = """You check whether an answer is grounded in its sources.
You get numbered CONTEXT passages and an ANSWER written from them.
Split the ANSWER into its factual claims (ignore citation markers like [1]).
For each claim decide if the CONTEXT supports it (stated or directly implied).
Claims that only use outside knowledge are NOT supported, even if true.

Reply with JSON only:
{"claims": [{"claim": "<short claim>", "supported": true | false}]}"""

VERDICT_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


# --------------------------------------------------------------------------- #
# Judging
# --------------------------------------------------------------------------- #
def parse_json(text: str) -> dict:
    """Parse the judge's JSON, tolerating ```json fences or text around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in judge reply: {text[:200]!r}")
    return json.loads(match.group(0))


def _ask_json(judge, system: str, user: str, retries: int = 2) -> dict:
    for attempt in range(retries + 1):
        reply = judge.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        try:
            return parse_json(reply.content)
        except (ValueError, json.JSONDecodeError):
            if attempt == retries:
                raise
    raise AssertionError("unreachable")


def judge_correctness(judge, question: str, evidence: str, answer: ChatAnswer) -> dict:
    if answer.dont_know:
        return {"verdict": "incorrect", "reason": "said it does not know", "score": 0.0}
    out = _ask_json(judge, CORRECTNESS_PROMPT,
                    f"QUESTION: {question}\nREFERENCE: {evidence}\nANSWER: {answer.answer}")
    verdict = str(out.get("verdict", "incorrect")).lower()
    return {"verdict": verdict, "reason": out.get("reason", ""),
            "score": VERDICT_SCORE.get(verdict, 0.0)}


def judge_faithfulness(judge, answer: ChatAnswer) -> dict | None:
    """Share of the answer's claims supported by its passages (None for refusals)."""
    if answer.dont_know or not answer.sources:
        return None
    context = "\n\n".join(f"[{s.number}] {s.text}" for s in answer.sources)
    out = _ask_json(judge, FAITHFULNESS_PROMPT, f"CONTEXT:\n{context}\n\nANSWER: {answer.answer}")
    claims = out.get("claims") or []
    if not claims:
        return {"score": 1.0, "claims": []}
    supported = sum(bool(c.get("supported")) for c in claims)
    return {"score": supported / len(claims), "claims": claims}


def cites_evidence(answer: ChatAnswer, evidence: str) -> bool:
    return any(evidence in s.text for s in answer.cited_sources)


def context_has(answer: ChatAnswer, evidence: str) -> bool:
    return any(evidence in s.text for s in answer.sources)


# --------------------------------------------------------------------------- #
# Running a system over the cases
# --------------------------------------------------------------------------- #
@dataclass
class System:
    name: str
    chat: RAGChat
    memory: bool = True  # pass earlier turns (follow-up rewriting) or not


def run_case(system: System, judge, case: dict) -> dict:
    """Answer one case and grade it. case: {kind, id, turns: [{question, evidence?}]}."""
    history: list[dict] = []
    for turn in case["turns"][:-1]:  # earlier turns: answered, not scored
        prev = system.chat.ask(turn["question"], history)
        history += [{"role": "user", "content": turn["question"]},
                    {"role": "assistant", "content": prev.answer}]
    final = case["turns"][-1]
    answer = system.chat.ask(final["question"], history if system.memory else None)
    row = {"id": case["id"], "kind": case["kind"], "question": final["question"],
           "searched": answer.standalone_question, "answer": answer.answer,
           "dont_know": answer.dont_know, "cited": answer.cited,
           "sources": [s.label for s in answer.sources]}
    if case["kind"] == "unanswerable":
        row["correct_refusal"] = answer.dont_know
        faith = judge_faithfulness(judge, answer)
    else:
        evidence = final["evidence"]
        corr = judge_correctness(judge, final["question"], evidence, answer)
        faith = judge_faithfulness(judge, answer)
        row.update(correct=corr["score"], verdict=corr["verdict"], reason=corr["reason"],
                   cites_evidence=cites_evidence(answer, evidence),
                   context_has=context_has(answer, evidence))
    row["faithful"] = faith["score"] if faith else None
    row["unsupported"] = [c["claim"] for c in (faith or {}).get("claims", [])
                          if not c.get("supported")]
    return row


def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return statistics.mean(values) if values else None


def summarize(rows: list[dict]) -> dict:
    out: dict = {"n": len(rows)}
    faithful = [r["faithful"] for r in rows if r["faithful"] is not None]
    out["faithful"] = _mean(faithful)
    out["fully faithful"] = _mean([f == 1.0 for f in faithful])
    if rows and rows[0]["kind"] == "unanswerable":
        out["correct refusal"] = _mean([r["correct_refusal"] for r in rows])
    else:
        out["correct"] = _mean([r["correct"] for r in rows])
        out["cites evidence"] = _mean([r["cites_evidence"] for r in rows])
        out["context has it"] = _mean([r["context_has"] for r in rows])
        out["false refusal"] = _mean([r["dont_know"] for r in rows])
    return out


def load_cases(eval_set: Path, extra: Path, limit: int | None) -> tuple[list[str], list[dict]]:
    data = json.loads(eval_set.read_text(encoding="utf-8"))
    items = data["items"]
    if limit and limit < len(items):  # evenly spaced sample, so every speech is covered
        step = len(items) / limit
        items = [items[int(i * step)] for i in range(limit)]
    cases = [{"kind": "single-turn", "id": it["id"],
              "turns": [{"question": it["question"], "evidence": it["evidence"]}]}
             for it in items]
    if extra.exists():
        ex = json.loads(extra.read_text(encoding="utf-8"))
        if sorted(ex["sources"]) == sorted(data["sources"]):
            cases += [{"kind": "follow-up", "id": c["id"], "turns": c["turns"]}
                      for c in ex["conversations"]]
        cases += [{"kind": "unanswerable", "id": u["id"], "turns": [{"question": u["question"]}]}
                  for u in ex["unanswerable"]]
    return data["sources"], cases


def report(results: dict, args, n_chunks: int, sources: list[str]) -> str:
    kinds = ["single-turn", "follow-up", "unanswerable"]
    cols = {
        "single-turn": ["correct", "faithful", "fully faithful", "cites evidence",
                        "context has it", "false refusal"],
        "follow-up": ["correct", "faithful", "cites evidence", "context has it",
                      "false refusal"],
        "unanswerable": ["correct refusal", "faithful"],
    }
    lines = [
        "# Answer-quality evaluation", "",
        f"- Corpus: {', '.join(f'`{Path(s).name}`' for s in sources)}, {n_chunks} chunks",
        f"- Answer model: `{args.model}`; judge model: `{args.judge_model}`; "
        "embeddings: OpenAI `text-embedding-3-small`",
        "- correct: judge vs the evidence quote (partial = 0.5). faithful: share of answer "
        "claims supported by the passages the model saw. cites evidence: a cited [n] passage "
        "contains the evidence. context has it: retrieval found the evidence.", "",
    ]
    for kind in kinds:
        present = [(name, res[kind]) for name, res in results.items() if res.get(kind)]
        if not present:
            continue
        lines += [f"## {kind} ({present[0][1]['n']} cases)", "",
                  "| system | " + " | ".join(cols[kind]) + " |",
                  "|---" * (len(cols[kind]) + 1) + "|"]
        for name, res in present:
            vals = ["n/a" if res.get(c) is None else f"{res[c]:.3f}" for c in cols[kind]]
            lines.append(f"| {name} | " + " | ".join(vals) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--eval-set", default=str(REPO_ROOT / "eval/eval_set_hard.json"))
    p.add_argument("--extra", default=str(REPO_ROOT / "eval/answer_eval_extra.json"))
    p.add_argument("--limit", type=int, default=None, help="sample N single-turn questions")
    p.add_argument("--model", default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-nano"))
    p.add_argument("--judge-model", default="gpt-4.1-mini")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--no-reranker", action="store_true", help="skip the cross-encoder system")
    p.add_argument("--out", default=str(REPO_ROOT / "eval/answer_results"))
    args = p.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set (put it in .env or the environment)")

    sources, cases = load_cases(Path(args.eval_set), Path(args.extra), args.limit)
    embeddings = get_embeddings("openai")
    llm, judge = get_llm(args.model), get_llm(args.judge_model)

    def make(config: RetrievalConfig) -> RAGChat:
        chat = RAGChat(llm, embeddings, config)
        chat.add_files([REPO_ROOT / s for s in sources])
        chat.retrieve("warm up")  # build retrievers (and load the reranker) up front
        for s in chat.source_names:
            chat.retrieve(f"warm up {s}")
        return chat

    baseline = make(RetrievalConfig(mode="dense", k=3, use_reranker=False))
    best_cfg = RetrievalConfig(mode="hybrid", k=4, use_reranker=not args.no_reranker)
    best = make(best_cfg)
    best_name = "hybrid + rerank, k=4" if best_cfg.use_reranker else "hybrid, k=4"
    systems = [
        System("notebook baseline (Chroma k=3, no memory)", baseline, memory=False),
        System(f"{best_name}, no memory", best, memory=False),
        System(f"{best_name} + follow-up memory (app default)", best, memory=True),
    ]
    print(f"{len(best.chunks)} chunks, {len(cases)} cases, {len(systems)} systems")

    results: dict[str, dict] = {}
    per_case: dict[str, list[dict]] = {}
    for system in systems:
        # Memory only changes multi-turn cases, so the no-memory variant of the
        # best system is only run on those.
        todo = [c for c in cases if system.memory or system.chat is baseline
                or c["kind"] == "follow-up"]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as pool:
            rows = list(pool.map(lambda c: run_case(system, judge, c), todo))
        print(f"{system.name}: {len(rows)} cases in {time.perf_counter() - t0:.0f}s")
        per_case[system.name] = rows
        results[system.name] = {
            kind: summarize([r for r in rows if r["kind"] == kind])
            for kind in ("single-turn", "follow-up", "unanswerable")
            if any(r["kind"] == kind for r in rows)
        }

    text = report(results, args, len(best.chunks), sources)
    stem = Path(args.eval_set).stem.removeprefix("eval_set").strip("_")
    out = Path(f"{args.out}_{stem}" if stem else args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps({"summary": results, "per_case": per_case}, indent=2), encoding="utf-8")
    print(text)
    print(f"wrote {out.with_suffix('.md')} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
