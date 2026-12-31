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

## Dense vs Hybrid retrieval (Qdrant)

Exact-identifier and material-code queries (`q14`: `F-12`, `q15`: `1.4571`, `q16`: `G3Si1`, `q17`: `P235GH`) were added to `evals/questions.yaml` to evaluate Qdrant hybrid search (dense embeddings + deterministic BM25/sparse vectors fused via RRF) against dense-only retrieval on all 12 retrieval questions (`k=4`, `PA_VECTOR_STORE=qdrant`).

Commands to reproduce locally:

```bash
PA_VECTOR_STORE=qdrant uv run python scripts/ingest.py --reset
PA_VECTOR_STORE=qdrant uv run python evals/retrieval_eval.py --search-mode dense
PA_VECTOR_STORE=qdrant uv run python evals/retrieval_eval.py --search-mode hybrid
```

### Measured overall & category hit rates

| Search mode | Overall | combined | doc | outdated_revision | permission | Notes |
|---|---:|---:|---:|---:|---:|---|
| `dense` | **11/12 (92%)** | 2/3 | 6/6 | 1/1 | 2/2 | Missed `PP-2041-B` on `q03`; ranked `WPS-021` at #2 on `q16` (`G3Si1`) |
| `hybrid` (RRF) | **12/12 (100%)** | 3/3 | 6/6 | 1/1 | 2/2 | Fixed `q03` (`PP-2041-B` retrieved) and promoted `q16` (`WPS-021`) from rank #2 → #1 |

### Key differences observed

- **`q03` (`combined`, previously failed in dense-only):** Dense retrieval returned `BP-2041-1109, WPS-014-B, WPS-021, AB-2038` and missed `PP-2041-B`. Hybrid RRF promoted `PP-2041-B` into the top-4 (`BP-2041-1109, PB-2041, PP-2041-B, WPS-014-B`), lifting `combined` from `2/3` to `3/3` and overall retrieval hit rate from **92% → 100%**.
- **`q16` (`doc`, exact welding filler code `G3Si1`):** Dense retrieval ranked `WPS-021` at **rank #2** behind `WPS-014-B`; Hybrid RRF promoted `WPS-021` to **rank #1** via exact sparse token matching.
- **RBAC & revision filtering (`q04`, `q05`, `q12`, `q15`):** Both `vertraulichkeit` clearance filters and `is_current=True` filters held 100% across both dense and sparse RRF prefetches (zero leakage of `LB-2026` to `mitarbeiter` on `q05` and zero leakage of superseded `WPS-014-A` on `q04`/`q15`).

