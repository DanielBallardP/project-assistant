# Evaluation results

Setup: local model `google/gemma-4-12b-qat` (LM Studio), embeddings `bge-m3`. 13 questions, 3 runs per question and mode, on synthetic German documents and data. The checks are deterministic (expected and forbidden text, numbers, cited sources); there is no LLM judge.

First run: agent 32/39, plain RAG 27/39. Two agent expectations (q02, q08) asked for details the questions did not require (item IDs and a new delivery date). They were corrected, and the saved answers were rescored without new model runs: agent 38/39. The raw results file stays unchanged on disk.

## Known issues

- q11 (sum of booked hours): 1 of 15 agent runs hit the step limit after 300 s and returned an error, never a wrong number. 12 follow-up runs of the same question were clean. Later analysis showed that the cause for the failing run was unreachable database due to resource issues on the local machine; the step limit is the safety net.
- Plain RAG cannot answer database questions (q02, q08, q11) and misses the leak report on the compound question q03. That is the reason for the agent.
- The sample is small, so the numbers show direction, not precise rates.

## Overall

| Mode | Passed | Median seconds |
|---|---|---|
| agent | 38/39 (97%) | 46 |
| rag | 27/39 (69%) | 41 |

## By category

| Category | agent | rag |
|---|---|---|
| combined | 9/9 (100%) | 3/9 (33%) |
| doc | 6/6 (100%) | 6/6 (100%) |
| outdated_revision | 3/3 (100%) | 3/3 (100%) |
| permission | 6/6 (100%) | 6/6 (100%) |
| sql | 5/6 (83%) | 0/6 (0%) |
| unanswerable | 9/9 (100%) | 9/9 (100%) |

## By question

| Question | agent | rag |
|---|---|---|
| q01 | 3/3 | 3/3 |
| q02 | 3/3 | 0/3 |
| q03 | 3/3 | 0/3 |
| q04 | 3/3 | 3/3 |
| q05 | 3/3 | 3/3 |
| q06 | 3/3 | 3/3 |
| q07 | 3/3 | 3/3 |
| q08 | 3/3 | 0/3 |
| q09 | 3/3 | 3/3 |
| q10 | 3/3 | 3/3 |
| q11 | 2/3 ~ | 0/3 |
| q12 | 3/3 | 3/3 |
| q13 | 3/3 | 3/3 |

~ = unstable: passed in some runs and failed in others.

## Failed checks

- q02 rag: contains 'Kühlwasserring' x3, contains 'Lieferverzug' x3, contains 'SN-B-27' x3
- q03 rag: cites PP-2041-B x3
- q08 rag: contains 'Lieferverzug' x3, contains 'Rohrwerk Steyrtal GmbH' x1
- q11 agent: completed x1, number 531.5 x1
- q11 rag: number 531.5 x3

## Dense vs. Hybrid retrieval (Qdrant)

Exact-identifier retrieval questions (`q14` `F-12`, `q15` `1.4571`, `q16` `G3Si1`, `q17` `P235GH`) were added to `evals/questions.yaml`, and `evals/retrieval_eval.py` now supports `--search-mode dense|hybrid`.

| Search mode | Hit rate (k=4) | Notes |
|---|---|---|
| `dense` | _Pending live embedding run_ | Run `PA_VECTOR_STORE=qdrant uv run python evals/retrieval_eval.py --search-mode dense` with a configured embedding server |
| `hybrid` | _Pending live embedding run_ | Run `PA_VECTOR_STORE=qdrant uv run python evals/retrieval_eval.py --search-mode hybrid` with a configured embedding server |

Note: the offline CI sandbox cannot reach an external embedding API, so live dense vs. hybrid benchmark numbers should be filled in after running the commands above against the configured embedding model.
