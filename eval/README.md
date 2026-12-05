# Retrieval evaluation

`eval/evaluate.py` compares five retrieval setups on the same corpus and questions:

| system | what it is |
|---|---|
| dense (Chroma only) | the notebook's original retriever: Chroma similarity search |
| bm25 only | BM25 keyword search over the same chunks |
| hybrid (BM25 + Chroma, RRF) | LangChain `EnsembleRetriever` fusing both with reciprocal rank fusion |
| dense + rerank | Chroma top-20, rescored by a cross-encoder |
| hybrid + rerank | hybrid top-20, rescored by a cross-encoder |

## Run it

```bash
pip install -r requirements.txt
python eval/evaluate.py                       # free local embeddings (all-MiniLM-L6-v2)
python eval/evaluate.py --embeddings openai   # text-embedding-3-small, as in the notebook (needs OPENAI_API_KEY)
python eval/evaluate.py --eval-set eval/eval_set_hard.json   # harder set: 3 speeches, 176 questions
```

Results are written to `eval/results_<embeddings>.md` (or `results_hard_<embeddings>.md` for the hard set),
plus a `.json` with per-query rankings (not committed).

## Results

Full tables (split by question type) are in `results_*.md`. Recall@1 / recall@3 / MRR@10:

**Hard set: 3 speeches, 151 chunks, 176 questions** (`results_hard_*.md`)

| system | MiniLM embeddings | OpenAI `text-embedding-3-small` |
|---|---|---|
| dense (Chroma only), baseline | 0.506 / 0.744 / 0.648 | 0.693 / 0.869 / 0.792 |
| bm25 only | 0.784 / 0.875 / 0.835 | 0.784 / 0.875 / 0.835 |
| hybrid (BM25 + Chroma, RRF) | 0.665 / 0.864 / 0.774 | 0.801 / 0.892 / 0.859 |
| dense + rerank | 0.841 / 0.949 / 0.893 | **0.881 / 0.977 / 0.929** |
| hybrid + rerank | **0.864 / 0.972 / 0.916** | 0.875 / 0.977 / 0.925 |

**Original set: 1 speech, 48 chunks, 60 questions** (`results_huggingface.md`, `results_openai.md`)

| system | MiniLM embeddings | OpenAI `text-embedding-3-small` |
|---|---|---|
| dense (Chroma only), baseline | 0.700 / 0.950 / 0.827 | 0.850 / 1.000 / 0.919 |
| hybrid (BM25 + Chroma, RRF) | 0.783 / 0.933 / 0.858 | 0.833 / 0.933 / 0.889 |
| dense + rerank | 0.867 / 0.983 / 0.929 | **0.883 / 0.983 / 0.938** |
| hybrid + rerank | 0.867 / 0.983 / 0.929 | 0.867 / 0.983 / 0.929 |

What this shows:

- **The cross-encoder reranker is the most reliable win.** On the hard set it lifts recall@1 from 0.51 to
  0.86 (MiniLM) and from 0.69 to 0.88 (OpenAI), and cuts "top chunk from the wrong speech" from 35% / 23%
  to about 7%. It costs roughly 1 s per query on CPU for 20 candidates.
- **Hybrid helps when the corpus has look-alike passages.** On the hard set, without a reranker, hybrid beats
  dense on every measure for both embedding models (OpenAI recall@1 0.69 to 0.80, MRR 0.79 to 0.86), and
  helps paraphrased questions too. On the single easy speech it only helps MiniLM's top-1 and slightly hurts
  recall@3, because the dense retriever already finds nearly everything there.
- **With a reranker, hybrid matters less.** Hybrid + rerank is the best setup with MiniLM embeddings
  (0.864 vs 0.841 recall@1 on the hard set). With OpenAI embeddings, dense + rerank and hybrid + rerank are
  within one question of each other (0.881 vs 0.875). The dense top 20 already holds the answer about 99%
  of the time, so BM25 adds little for the reranker.
- **BM25 alone is strong here** (recall@1 0.78 on the hard set), because these speeches are full of names and
  numbers. Expect it to be weaker on prose with fewer distinctive terms.
- **The 0.3/0.7 dense-weighted hybrid did not beat equal weights** on the hard set, so 0.5/0.5 stays the default.

## Metrics

- **recall@k**: share of questions where a chunk containing the answer is in the top k. Every question has
  one answer fact, so this equals hit rate: it tells you how often the LLM actually receives the answer
  when it gets k chunks (the notebook passes 3 or 4).
- **MRR@10**: mean of 1 / rank of the first answer-bearing chunk (0 if it is not in the top 10).

## How the eval set was made

There was no labeled set in the repo, so `eval_set.json` was built by hand from the source document
(`data/2024_state_of_the_union.txt`, the file the notebook loads):

1. 60 questions were written by reading the speech, each about one specific fact.
2. Each question carries an `evidence` string, an exact quote from the speech that answers it.
   A chunk counts as relevant if it contains that quote. Relevance is recomputed at run time, so the
   labels stay valid if chunk size or overlap change. (`relevant_chunk_ids` in the file is the
   reference labeling for the default 1000/200 chunking; 6 questions have two relevant chunks because
   of chunk overlap.)
3. Questions are tagged by style so the results show where each method helps:
   - **lexical** (35): the question reuses distinctive words from the answer, such as names, numbers or
     bill titles ("How many asylum officers would the border bill add?").
   - **paraphrase** (25): the question avoids the speech's wording ("How far has the rise in consumer
     prices fallen?" for "Inflation has dropped from 9% to 3%").

Caveats: one author wrote the questions, the corpus is small (48 chunks), and lexical questions
naturally favour BM25. Treat the numbers as a sanity check for this document, not a general benchmark.

## The harder set (`eval_set_hard.json`)

The first set turned out to be easy: one 48-chunk speech, and Chroma's top 20 always held the answer. The hard
set makes retrieval work for it:

- **Three speeches instead of one.** The corpus is the 2022, 2023 and 2024 State of the Union addresses
  (151 chunks). They cover the same topics (Ukraine, insulin, chips, infrastructure, taxes) with different
  numbers and stories, so every question has close distractors from the other years. The 2022 text is the
  copy LangChain's docs use; the 2023 text was converted from the Congressional Record (paragraphs
  re-joined, page markers removed).
- **176 questions, 102 of them paraphrased.** It keeps the 60 original questions and adds 116 new ones
  (47 on 2022, 50 on 2023, 19 more paraphrases on 2024), written the same way: one fact each, with an exact
  evidence quote.
- **Cross-speech facts.** A chunk counts as relevant if it contains the evidence quote, in any speech. Nine
  questions have evidence that appears in two speeches (for example "$10 a vial" for insulin), and either
  speech's chunk counts. Questions were worded around details unique to one speech where possible.
- **Extra column: "top-1 from wrong speech".** This is the share of questions where the top chunk came from a
  different speech than the answer, which shows how often the retriever confuses similar passages across years.
- **Extra row: dense-weighted hybrid.** RRF with weights 0.3 (BM25) / 0.7 (Chroma), to show the effect of the
  weight knob. It was not tuned on this set; 0.3/0.7 is just a single alternative setting.

## Answer quality (`answer_eval.py`)

`evaluate.py` only checks whether the right chunk is retrieved. `answer_eval.py` runs the full chat
engine and grades the answers with an LLM judge:

```bash
python eval/answer_eval.py              # needs OPENAI_API_KEY; all 176 + 22 cases
python eval/answer_eval.py --limit 30   # quick check on 30 questions
```

| metric | meaning |
|---|---|
| correct | judge compares the answer with the evidence quote (correct 1, partial 0.5) |
| faithful | share of the answer's claims supported by the passages the model was given |
| fully faithful | share of answers with no unsupported claim |
| cites evidence | a passage the answer cites with [n] contains the evidence |
| context has it | the evidence was among the passages given to the model |
| false refusal | "I don't know" although the speeches answer it |
| correct refusal | "I don't know" on the 12 unanswerable questions in `answer_eval_extra.json` |

Follow-up cases are the 10 two-turn conversations in `answer_eval_extra.json`; only the second
question ("what about 2023?") is scored. Results go to `answer_results_<set>.md`.

### Results (`answer_results_hard.md`, gpt-4o-mini answers, gpt-4.1-mini judge)

| system | single-turn correct | faithful | false "I don't know" | follow-up correct |
|---|---|---|---|---|
| notebook baseline (Chroma k=3, no memory) | 0.866 | 0.982 | 6.8% | 0.50 |
| hybrid + rerank, k=4, no memory | | | | 0.50 |
| hybrid + rerank, k=4 + follow-up memory (app) | **0.940** | **0.997** | **1.7%** | **0.95** |

All 12 unanswerable questions were refused by both systems. Run on commit `cfe35b2`; the only later
change is one prompt line asking the model to use passages from the document a question names.
The judge is an LLM and can be lenient (one follow-up answer about the corporate minimum tax was
graded correct for a question about the billionaire minimum tax), so treat small differences with care.
