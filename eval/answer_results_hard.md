# Answer-quality evaluation

- Corpus: `2022_state_of_the_union.txt`, `2023_state_of_the_union.txt`, `2024_state_of_the_union.txt`, 151 chunks
- Answer model: `gpt-4o-mini`; judge model: `gpt-4.1-mini`; embeddings: OpenAI `text-embedding-3-small`
- correct: judge vs the evidence quote (partial = 0.5). faithful: share of answer claims supported by the passages the model saw. cites evidence: a cited [n] passage contains the evidence. context has it: retrieval found the evidence.

## single-turn (176 cases)

| system | correct | faithful | fully faithful | cites evidence | context has it | false refusal |
|---|---|---|---|---|---|---|
| notebook baseline (Chroma k=3, no memory) | 0.866 | 0.982 | 0.976 | 0.852 | 0.869 | 0.068 |
| hybrid + rerank, k=4 + follow-up memory (app default) | 0.940 | 0.997 | 0.994 | 0.960 | 0.983 | 0.017 |

## follow-up (10 cases)

| system | correct | faithful | cites evidence | context has it | false refusal |
|---|---|---|---|---|---|
| notebook baseline (Chroma k=3, no memory) | 0.500 | 1.000 | 0.500 | 0.500 | 0.200 |
| hybrid + rerank, k=4, no memory | 0.500 | 1.000 | 0.600 | 0.700 | 0.200 |
| hybrid + rerank, k=4 + follow-up memory (app default) | 0.950 | 0.950 | 0.900 | 1.000 | 0.000 |

## unanswerable (12 cases)

| system | correct refusal | faithful |
|---|---|---|
| notebook baseline (Chroma k=3, no memory) | 1.000 | n/a |
| hybrid + rerank, k=4 + follow-up memory (app default) | 1.000 | n/a |
