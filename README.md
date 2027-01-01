# Project Assistant

[![CI](https://github.com/DanielBallardP/project-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielBallardP/project-assistant/actions/workflows/ci.yml)

A small assistant for project managers in industrial plant construction. It answers German questions from two sources: internal documents (test reports, work procedures, meeting minutes) and a project database (booked hours, material, open items). It cites the documents it used, respects document confidentiality, and says so when it does not know.

Runs either **fully locally** (LM Studio, local ChromaDB or Qdrant with Hybrid RRF search, local SQLite) or **containerized in the cloud** (Google Cloud Run + Gemini API + Microsoft Entra ID). All data is synthetic.

## Live demo

Both deployments run from the exact same `Dockerfile` on Google Cloud Run (`europe-west1`), differing only in environment variables *(scale-to-zero: first load after idle takes ~5 seconds)*:

- **Public interactive showcase (Mock OIDC RS256 + JWKS):** https://project-assistant-39911427601.europe-west1.run.app/
  No account required. Use the top-right persona switcher to compare `Peter Gruber (Mitarbeiter)` (confidential docs hidden), `Sabine Wimmer (Projektleitung)` (confidential docs cited), `Ohne Rolle (403-Test)` (fail-closed RBAC), and `Abgemeldet (401-Test)`. Every request still goes through real RS256 + JWKS cryptographic verification.
- **Live Microsoft Entra ID deployment:** https://project-assistant-entra-39911427601.europe-west1.run.app/
  Real OAuth 2.0 Authorization Code + PKCE sign-in via `@azure/msal-browser` against Microsoft Entra ID (`/mock-oidc` is not mounted). Access requires an account assigned an App Role in the tenant.

### Guided walkthrough (for reviewers)

Open the **public showcase** above and try these four German prompts (taken from [`evals/questions.yaml`](evals/questions.yaml)) to see the core capabilities in action:

1. **Role-based confidentiality & fail-closed RBAC** *(Agent or Plain RAG)*
   > `Welche Bewertung hat die Rohrwerk Steyrtal GmbH in der Lieferantenbewertung 2026?`
   - **Peter Gruber (`Mitarbeiter`):** Abstains (*„Dazu finde ich nichts in den Dokumenten.“*) — the confidential supplier evaluation (`LB-2026`) is excluded inside the vector store (ChromaDB / Qdrant) before the LLM ever sees it.
   - **Sabine Wimmer (`Projektleitung`):** Answers **Gesamtnote 3,2** (71 % Liefertreue) with clickable citation **`[LB-2026]`**.
   - **Ohne Rolle (`403-Test`):** Blocked with **HTTP 403** (*„Zugriff verweigert“*) — a valid JWT without an assigned App Role fails closed.

2. **Combined document search + SQL database query** *(Agent mode, any assigned role)*
   > `Welche Verzögerung bei der Rohrlieferung wurde im Baubesprechungsprotokoll genannt, und welcher offene Punkt aus der SQL-Datenbank bezieht sich darauf?`
   - **Expected:** The agent calls both `search_documents` and `query_database`, combining the **3-week delay** for Rohrwerk Steyrtal GmbH (`[BP-2043-1105]`) with open item **`OP-004`** (*Lieferverzug Rohre*, status *in Arbeit*, due `30.11.2026`) from SQLite.

3. **Why Agent beats Plain RAG (SQL-only question + honest abstention)** *(any assigned role)*
   > `Wie viele Stunden wurden insgesamt auf Projekt P-2041 gebucht?`
   - **Agent mode (`Dokumente + Datenbank`):** Queries the `stunden` table via read-only SQL and returns **`531,5 Stunden`**.
   - **Plain RAG mode (`Nur Dokumente (RAG)`):** Abstains (*„Dazu finde ich nichts in den Dokumenten.“*) — Plain RAG only searches Markdown documents and has no database tool, so it refuses to guess instead of hallucinating a number.

4. **Current-revision filtering (ignoring superseded specs)** *(Agent or Plain RAG, any assigned role)*
   > `Wie hoch ist die maximale Zwischenlagentemperatur nach WPS-014?`
   - **Expected:** Returns **`150 °C`** citing **`[WPS-014-B]`** — never the superseded **`200 °C`** from `WPS-014-A`, because outdated revisions are filtered out at retrieval time (`is_current = true`).

*(Bonus: try `Welchen Umsatz hatte die Firma 2025?` to verify the assistant abstains on out-of-scope questions rather than confusing project budgets with company revenue.)*

## Architecture

```mermaid
flowchart LR
    UI["Browser UI<br/>plain JS + MSAL.js (PKCE)"]
    IDP["Microsoft Entra ID<br/>(or embedded/local Mock OIDC)"]
    UI <-->|"Login / Access Token"| IDP
    UI <-->|"POST (Bearer JWT / Demo) / SSE"| API["FastAPI<br/>auth.py (RS256 + JWKS)<br/>+ rate_limit.py + audit.py"]
    API -->|"fetch & cache JWKS"| IDP
    API -->|"/agent/stream"| AGENT["LangGraph agent<br/>ChatOpenAI / Gemini"]
    API -->|"/chat/stream (plain RAG)"| RAG["Retrieval"]
    API <-->|"plain RAG (LLMClient, if hits)"| LLM["LLM<br/>LM Studio / Gemini"]
    AGENT <-->|"tool loop"| LLM
    AGENT -->|"search_documents<br/>(server-bound role)"| RAG
    AGENT -->|"query_database<br/>(server-bound role)"| SQL["SQL tool<br/>SELECT / WITH + column RBAC"]
    RAG --> EMB["Embeddings<br/>bge-m3 / gemini-embedding-001"]
    RAG --> STORE[("Vector store: Qdrant / Chroma<br/>dense + BM25 sparse RRF<br/>role + is_current filter")]
    RAG --> RERANK["Reranker hook<br/>(default NoOpReranker)"]
    SQL --> DB[("SQLite<br/>read-only + per-role authorizer")]
```

A more comprehensive diagram can be viewed here: https://gitdiagram.com/danielballardp/project-assistant

Two modes share one UI:

- **Agent** (`POST /agent/stream`): a LangGraph agent decides per question whether to search documents, query the database, or both.
- **Plain RAG** (`POST /chat/stream`): retrieval plus one LLM call, documents only. It is the baseline for the evaluation.

Both endpoints stream Server-Sent Events: `tool` steps (agent only), `sources`, the answer, `citations`, `db_evidence` (agent SQL queries + result preview when `query_database` runs), then `done` or `error`. The agent endpoint sends the answer in one piece after its tool steps; the plain RAG endpoint streams tokens.

## Quick start

Prerequisites: Python 3.13, [uv](https://docs.astral.sh/uv/), and [LM Studio](https://lmstudio.ai/) with a chat model that supports tool calling (tested: `google/gemma-4-12b-qat`) and the embedding model `text-embedding-bge-m3`. Start the LM Studio server (default `http://localhost:1234`).

```powershell
git clone <repository-url>
cd project-assistant
uv sync
cp env.example .env          # then set PA_LLM_MODEL to the ID shown by LM Studio
```

Prepare the data once (defaults to ChromaDB; set `PA_VECTOR_STORE=qdrant` for Qdrant + Hybrid Dense/BM25 RRF search):

```powershell
uv run python scripts/build_db.py          # SQLite database from data/schema.sql and data/sql/*.csv
uv run python scripts/ingest.py --reset    # chunk, embed and index data/docs
```

To enable **Qdrant + Hybrid Search** (local disk `data/qdrant` by default, or remote via `PA_QDRANT_URL` + `PA_QDRANT_API_KEY`):

```powershell
$env:PA_VECTOR_STORE = "qdrant"
$env:PA_SEARCH_MODE = "hybrid"             # "hybrid" (default, Dense + BM25/Sparse RRF) or "dense"
uv run python scripts/ingest.py --reset
```

Run the app and open http://127.0.0.1:8000:

```powershell
uv run uvicorn project_assistant.main:app
```

Use the dropdowns to switch between Agent and Plain RAG, and between the roles "Mitarbeiter" and "Projektleitung" (see [Guided walkthrough](#guided-walkthrough-for-reviewers) above for sample questions and expected results).

The embedding model used for indexing and for queries must be the same. The index remembers it and refuses to mix models; rebuild with `ingest.py --reset` after changing it.

## Authentication

All active protected endpoints (`/chat/stream`, `/agent/stream`, `/me`, plus `/chat` when `PA_ENABLE_RAW_CHAT=true`) resolve caller identity through a FastAPI dependency (`src/project_assistant/auth.py`). Three setups are supported without changing application code:

1. **Demo mode (`PA_AUTH_MODE=demo`, default):** Uses the `X-Demo-Role` header so anyone can clone and run the app and evaluation suite locally without an Azure tenant.
2. **Mock OIDC (`PA_AUTH_MODE=entra` + `PA_ENABLE_MOCK_OIDC=true` or `scripts/mock_oidc.py`):** Runs the exact same production RS256 + JWKS token verifier completely offline. Generates an RSA-2048 keypair, serves `/.well-known/jwks.json`, and powers the browser persona switcher (including an unassigned user to test fail-closed `403` responses):

   ```powershell
   # Single-port embedded mode (used on the public Cloud Run showcase):
   $env:PA_AUTH_MODE="entra"
   $env:PA_ENABLE_MOCK_OIDC="true"
   uv run uvicorn project_assistant.main:app
   ```

   *(Or run `uv run python scripts/mock_oidc.py` in a separate terminal on port `8001` and set `PA_ENTRA_ISSUER`, `PA_ENTRA_JWKS_URI`, `PA_ENTRA_CLIENT_ID`, and `PA_ENTRA_DEV_TOKEN_URL` — useful for running `evals.answer_eval --mock-oidc-url`.)*

3. **Microsoft Entra ID (`PA_AUTH_MODE=entra`):** Real OAuth 2.0 Authorization Code + PKCE in the browser (`@azure/msal-browser`, dynamically loaded only in this mode). Configure a single-tenant App Registration with SPA redirect URI `http://127.0.0.1:8000`, exposed API scope `api://<client-id>/access_as_user`, v2.0 access tokens (`requestedAccessTokenVersion: 2`), and App Roles `mitarbeiter` and `projektleitung`. Then set in `.env`:

   ```dotenv
   PA_AUTH_MODE=entra
   PA_ENTRA_TENANT_ID=<your-tenant-id>
   PA_ENTRA_CLIENT_ID=<your-client-id>
   ```

In `entra` mode, `X-Demo-Role` is completely ignored. FastAPI fetches and caches public signing keys from the JWKS endpoint (with a refresh cooldown on unknown `kid`s), verifies `RS256`, `iss`, `aud`, `exp`, `nbf`, and `scp`, and fails closed with `401` (invalid/missing token) or `403` (valid user without an assigned App Role).

## Cloud deployment (Docker & Google Cloud Run)

The repository includes a non-root `python:3.13-slim` + `uv` [`Dockerfile`](Dockerfile) and an auto-bootstrap entrypoint (`scripts/start.py`) that builds `data/project.db` and embeds `data/docs/*.md` into the configured vector store (ChromaDB or Qdrant) on first boot (~3 seconds with Gemini embeddings), then starts Uvicorn on `$PORT`. `Dockerfile` sets `PA_REFERENCE_DATE=2026-11-20` to match the synthetic dataset (override or unset in production to default to `date.today()`), and structured JSON audit logs are emitted to `stdout` for automatic Cloud Logging ingestion (optionally also appended to `PA_AUDIT_LOG_PATH`).

To run against Google Gemini (e.g. on Google Cloud Run in `europe-west1` with `min-instances=0`, `max-instances=1`, `1 GiB` RAM, and request-based billing):

- Set `PA_LLM_PROVIDER=gemini`, `PA_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `PA_LLM_API_KEY=<key>`, `PA_LLM_MODEL=gemini-3.5-flash-lite`, `PA_EMBEDDING_MODEL=gemini-embedding-001`, and `PA_RATE_LIMIT_PER_MINUTE=20`.
- Optionally set `PA_VECTOR_STORE=qdrant` (`PA_SEARCH_MODE=hybrid`) with either local disk (`PA_QDRANT_PATH`) or a managed Qdrant endpoint (`PA_QDRANT_URL` + `PA_QDRANT_API_KEY`).
- For the **public showcase service**, set `PA_AUTH_MODE=entra` and `PA_ENABLE_MOCK_OIDC=true`.
- For the **Microsoft Entra ID service**, set `PA_AUTH_MODE=entra`, `PA_ENTRA_TENANT_ID`, and `PA_ENTRA_CLIENT_ID` (leave `PA_ENABLE_MOCK_OIDC` unset so `/mock-oidc` is not mounted), and register the service's HTTPS URL as a SPA Redirect URI in Entra ID.

## Design decisions

- **Provider-independent LLM & auth layers.** Both LLM access (`LLMClient` / `BaseChatModel`, unified in `src/project_assistant/llm.py` alongside `UsageMeter`) and JWT verification (`TokenVerifier`) sit behind small Python protocols, and tests use fakes or ephemeral RSA-2048 keys. `PA_LLM_PROVIDER=openai_compatible` talks to LM Studio or any OpenAI-compatible server; `PA_LLM_PROVIDER=gemini` uses native `ChatGoogleGenerativeAI` for the LangGraph agent so Gemini 3.x multi-turn `thought_signature` metadata is preserved across tool calls. In `entra` mode, the exact same `JwksTokenVerifier` runs against real Microsoft Entra ID and Mock OIDC with zero mock branches in production auth code.
- **Dynamic, role-filtered system prompt.** `build_system_prompt()` in `agent.py` assembles the reference date (`PA_REFERENCE_DATE`, defaulting to `date.today()`), role-filtered SQLite schema introspection (`introspect_schema()`, hiding `budget_eur` and `kosten_eur` from `mitarbeiter` sessions), and versioned domain scope/column notes (`data/domain_context.yaml`) per request instead of hardcoding live domain state in static prompt prose.
- **Inspectable SQL provenance & structured audit trail.** Every `query_database` invocation records `SqlEvidence` (executed SQL, columns, up to 20 preview rows, row count, truncation, and denied/error flags), streams it via `event: db_evidence`, and renders a collapsible *"Datenbankabfrage (Nachweis)"* card in the UI. Every `/chat/stream` and `/agent/stream` request emits one JSON `AuditRecord` (identity, role, retrieved/cited/unknown doc IDs, SQL queries, latency, and `UsageMeter` token counts) to `project_assistant.audit` (`stdout`) and optionally `PA_AUDIT_LOG_PATH`.
- **Pluggable vector store, Hybrid RRF search & Reranker hook.** `src/project_assistant/rag/store.py` defines `VectorStoreProtocol` implemented by both `ChromaVectorStore` (default, aliased as `VectorStore` for compatibility) and `QdrantVectorStore` (`PA_VECTOR_STORE=qdrant`, supporting `:memory:`, local `PA_QDRANT_PATH`, or remote `PA_QDRANT_URL` + `PA_QDRANT_API_KEY`). In `hybrid` mode (`PA_SEARCH_MODE=hybrid`, default), Qdrant fuses named dense vectors and deterministic offline BM25-style sparse vectors via `Prefetch` + `FusionQuery(Fusion.RRF)`, preserving exact `vertraulichkeit` RBAC and `is_current` payload filters on both prefetches. `src/project_assistant/rag/reranker.py` exposes a `Reranker` protocol (default `NoOpReranker`) wired into `retrieve()`.
- **Retrieval.** Heading-aware chunking keeps tables whole, and every chunk starts with a context header (title, type, document ID, revision, project). Superseded revisions stay indexed but are filtered out by default.
- **Embedding model chosen by measurement.** `bge-m3` separated two near-identical test reports (strand A and B) better than `nomic-embed-text` in a small comparison script (`scripts/embedding_check.py`).
- **Citations vs. sources.** The UI shows the documents the answer actually cites as sources. Other retrieved documents are collapsed. Citations of documents that were never retrieved are logged and ignored.
- **Abstention.** If nothing is retrieved, the model is not called. If the tool results do not support an answer, the agent must say so with a fixed sentence, which the evaluation checks.
- **Notes on local models.** Larger models that did well in benchmarks did not fit into 27 GB of RAM next to the embedding model. Reasoning-distilled models were slow and leaked template tokens such as `</think>` into answers.

## Security layers

| Layer | Where | Guards against |
|---|---|---|
| Entra ID / OIDC JWT verification & App Roles RBAC | `auth.py` on `/chat`, `/chat/stream`, `/agent/stream`, `/me` | forged/expired tokens (`RS256` pinned, `iss`/`aud`/`scp` verified, async JWKS cache with key rotation & cooldown), unassigned users (fail-closed `403`), and `X-Demo-Role` header spoofing (ignored in `entra` mode) |
| Per-IP sliding-window rate limiting | `rate_limit.py` on `/chat`, `/chat/stream`, `/agent/stream` (`PA_RATE_LIMIT_PER_MINUTE`) | runaway clients or bots exhausting cloud LLM API quotas (`429` + `Retry-After`, proxy-aware `X-Forwarded-For`) |
| Role clearance and current-revision filter | inside the vector query | confidential documents entering the context; the prompt is never used for access control |
| Role bound by the server | agent tools are built per request | the model choosing its own role |
| SELECT-only SQL & column RBAC | `sql_tool.py`: statement check, read-only connection, per-role authorizer allow-list + column deny-list (`budget_eur`, `kosten_eur` for `mitarbeiter`; blocks `sqlite_master`), one statement, row limit, timeout | writes, `ATTACH`/`PRAGMA`, schema scraping, unauthorized financial column reads, runaway queries |
| Context is data | system prompt and a structural test | instructions hidden in documents (model behaviour is not covered by the evaluation yet) |
| Generic client errors | both streaming endpoints | leaking internal error details |
| Raw `/chat` disabled by default | `main.py` (`PA_ENABLE_RAW_CHAT=false`) | bypassing retrieval, RBAC, abstention, and citation verification |
| Structured audit trail & token metering | `audit.py` + `llm.py` (`UsageMeter`) on `/chat/stream` and `/agent/stream` | opaque model behavior or unaccounted access (logs identity, role, docs/SQL accessed, citations, tokens, latency) |

## Evaluation

Two checks, both under `evals/`:

- `evals/retrieval_eval.py`: does retrieval return the right documents, and none that are forbidden for a role? Runs all retrieval-asserted questions in `evals/questions.yaml` (currently 13, including exact industrial-identifier queries `q14`–`q17`: `F-12`, `1.4571`, `G3Si1`, `P235GH`, and budget confidentiality check `q18`) and supports `--search-mode dense|hybrid`.
- `evals/answer_eval.py`: end-to-end answer evaluation across document, SQL, combined, outdated revision, permission (including SQL financial-column RBAC cases `q18`–`q21`), and unanswerable questions (3 runs each, both modes; baseline table below covers the original 13 questions). The checks are deterministic: expected and forbidden text, numbers (German and English number formats; expected values are computed from the database), cited sources and forbidden sources.

**Qdrant Dense vs. Hybrid (BM25/Sparse RRF) retrieval (`12` retrieval questions, `k=4`):**

| Search mode | Overall | combined | doc | outdated_revision | permission | Notes |
|---|---:|---:|---:|---:|---:|---|
| `dense` | **11/12 (92%)** | 2/3 | 6/6 | 1/1 | 2/2 | Missed `PP-2041-B` on `q03`; `q16` (`G3Si1`) ranked `WPS-021` #2 |
| `hybrid` (RRF) | **12/12 (100%)** | 3/3 | 6/6 | 1/1 | 2/2 | Fixed `q03` and promoted `q16` (`WPS-021`) from rank #2 → #1 |

**End-to-end answer evaluation (original 13 questions × 3 runs):**

| Category | Agent | Plain RAG |
|---|---|---|
| combined | 9/9 | 3/9 |
| doc | 6/6 | 6/6 |
| outdated_revision | 3/3 | 3/3 |
| permission | 6/6 | 6/6 |
| sql | 5/6 | 0/6 |
| unanswerable | 9/9 | 9/9 |
| **overall** | **38/39** | **27/39** |

The first run scored 32/39 for the agent. Two expectations asked for details the questions never required and were corrected afterwards. The saved answers were rescored without new model runs. Details and known issues: [`evals/RESULTS.md`](evals/RESULTS.md).

```powershell
uv run pytest                                                                  # offline, no LM Studio or Azure needed
uv run python -m evals.retrieval_eval --search-mode hybrid                     # needs the index and the embedding model (dense | hybrid)
uv run python -m evals.answer_eval --modes agent --runs 3                      # needs the running app (start it without --reload)
uv run python -m evals.answer_eval --mock-oidc-url http://127.0.0.1:8001       # run evals with real RS256 Bearer tokens
uv run python -m evals.rescore                                                 # re-apply questions.yaml to saved answers
uv run python -m evals.report --file evals/results/answers.jsonl
```

## Known limitations

- Demo mode (`PA_AUTH_MODE=demo`, default so local runs and evals work without Azure) accepts an `X-Demo-Role` header. Set `PA_AUTH_MODE=entra` to enforce verified Microsoft Entra ID Bearer JWTs (RS256 + JWKS) and ignore the demo header. A single App Registration covers both SPA and API here; larger multi-service deployments typically split them into two registrations.
- SQLite stands in for a server database. A production version would use a read-only database login and the server's SQL dialect.
- Local inference (via LM Studio) is slow: roughly 30 to 120 seconds per agent answer.
- One of 15 agent runs of the "booked hours" question hit the step limit and returned an error (never a wrong number). The cause was unreachable database due to resource issues on the local machine.
- The evaluation is small (21 questions total in `evals/questions.yaml`: 13 retrieval-asserted + 8 SQL/SQL-permission/unanswerable) and uses synthetic data and string-based checks.

## Project layout

```
src/project_assistant/    app code: auth.py, mock_oidc.py, rate_limit.py, audit.py, agent.py, sql_tool.py, llm.py, main.py, rag/ (store.py: Chroma + Qdrant RRF, reranker.py, retrieval.py, chunking.py), static/ (UI + MSAL.js)
data/                     synthetic corpus (docs/), database seed data (sql/), schema.sql, domain_context.yaml, facts.yaml
scripts/                  start.py, ingest.py, build_db.py, seed_data.py, generate_docs.py, mock_oidc.py, run_agent.py, diagnostics
evals/                    questions.yaml, retrieval_eval.py (--search-mode dense|hybrid), answer_eval.py, RESULTS.md
tests/                    offline tests (fake LLM, fake vector store, in-memory Qdrant hybrid/RBAC/mismatch tests, rate-limiter tests, ephemeral RSA JWTs)
.github/workflows/ci.yml  GitHub Actions CI running ruff and pytest on every push/PR
Dockerfile                non-root Python 3.13 + uv container for Google Cloud Run
```

`data/facts.yaml` is the ground truth: documents and database rows are generated from it, so every expected answer is known.

Diagnostic scripts: `benchmark.py` (model speed and tool calls), `smoke_llm.py` (output format reliability), `embedding_check.py`, `probe_tools.py` and `raw_stream.py` (model behaviour), `search.py` (retrieval from the command line), `try_sql.py` (the read-only SQL tool), `chroma_smoke.py`, `probe_q03.py`.
