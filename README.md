# Project Assistant

A small assistant for project managers in industrial plant construction. It answers German questions from two sources: internal documents (test reports, work procedures, meeting minutes) and a project database (booked hours, material, open items). It cites the documents it used, respects document confidentiality, and says so when it does not know.

Everything runs locally: a local LLM through LM Studio, a local vector index, and a local SQLite file (with optional Microsoft Entra ID authentication or a local mock OIDC server). All data is synthetic.

## Architecture

```mermaid
flowchart LR
    UI["Browser UI<br/>plain JS + MSAL.js (PKCE)"]
    IDP["Microsoft Entra ID<br/>(or local mock_oidc.py)"]
    UI <-->|"Login / Access Token"| IDP
    UI <-->|"POST (Bearer JWT / Demo) / SSE"| API["FastAPI<br/>auth.py (RS256 + JWKS)"]
    API -->|"fetch & cache JWKS"| IDP
    API -->|"/agent/stream"| AGENT["LangGraph agent<br/>ChatOpenAI"]
    API -->|"/chat/stream (plain RAG)"| RAG["Retrieval"]
    API <-->|"plain RAG (LLMClient, if hits)"| LLM["Local LLM<br/>LM Studio"]
    AGENT <-->|"tool loop"| LLM
    AGENT -->|"search_documents<br/>(server-bound role)"| RAG
    AGENT -->|"query_database"| SQL["SQL tool<br/>SELECT / WITH only"]
    RAG --> EMB["Embeddings<br/>LM Studio (bge-m3)"]
    RAG --> CHROMA[("Chroma index<br/>role + is_current filter")]
    SQL --> DB[("SQLite<br/>read-only + authorizer")]
```

A more comprehensive diagram can be viewed here: https://gitdiagram.com/danielballardp/project-assistant

Two modes share one UI:

- **Agent** (`POST /agent/stream`): a LangGraph agent decides per question whether to search documents, query the database, or both.
- **Plain RAG** (`POST /chat/stream`): retrieval plus one LLM call, documents only. It is the baseline for the evaluation.

Both endpoints stream Server-Sent Events: `tool` steps (agent only), `sources`, the answer, `citations`, then `done` or `error`. The agent endpoint sends the answer in one piece after its tool steps; the plain RAG endpoint streams tokens.

## Quick start

Prerequisites: Python 3.13, [uv](https://docs.astral.sh/uv/), and [LM Studio](https://lmstudio.ai/) with a chat model that supports tool calling (tested: `google/gemma-4-12b-qat`) and the embedding model `text-embedding-bge-m3`. Start the LM Studio server (default `http://localhost:1234`).

```powershell
git clone <repository-url>
cd project-assistant
uv sync
cp env.example .env          # then set PA_LLM_MODEL to the ID shown by LM Studio
```

Prepare the data once:

```powershell
uv run python scripts/build_db.py          # SQLite database from data/schema.sql and data/sql/*.csv
uv run python scripts/ingest.py --reset    # chunk, embed and index data/docs
```

Run the app and open http://127.0.0.1:8000:

```powershell
uv run uvicorn project_assistant.main:app
```

Use the dropdowns to switch between agent and plain RAG, and between the roles "Mitarbeiter" and "Projektleitung". Example questions (German):

- `Welchen Prüfdruck hatte Strang A und wie viele Stunden hat Peter Gruber auf P-2041 gebucht?` (documents and database)
- `Welche Bewertung hat die Rohrwerk Steyrtal GmbH in der Lieferantenbewertung 2026?` (confidential document: answered as Projektleitung, not found as Mitarbeiter)
- `Wie hoch ist die maximale Zwischenlagentemperatur nach WPS-014?` (only the current revision is used)

The embedding model used for indexing and for queries must be the same. The index remembers it and refuses to mix models; rebuild with `ingest.py --reset` after changing it.

## Authentication

All protected endpoints (`/chat`, `/chat/stream`, `/agent/stream`, `/me`) resolve caller identity through a FastAPI dependency (`src/project_assistant/auth.py`). Three setups are supported without changing application code:

1. **Demo mode (`PA_AUTH_MODE=demo`, default):** Uses the `X-Demo-Role` header so anyone can clone and run the app and evaluation suite locally without an Azure tenant.
2. **Local Mock OIDC (`PA_AUTH_MODE=entra` + `scripts/mock_oidc.py`):** Runs the exact same production RS256 + JWKS token verifier completely offline. `scripts/mock_oidc.py` generates an RSA-2048 keypair, serves `/.well-known/jwks.json`, and powers a browser persona switcher (including an unassigned user to test fail-closed `403` responses):

   ```powershell
   # Terminal 1: local-only Mock OIDC / JWKS server
   uv run python scripts/mock_oidc.py

   # Terminal 2: FastAPI in Entra mode pointed at Mock OIDC
   $env:PA_AUTH_MODE="entra"
   $env:PA_ENTRA_CLIENT_ID="project-assistant-dev"
   $env:PA_ENTRA_ISSUER="http://127.0.0.1:8001"
   $env:PA_ENTRA_JWKS_URI="http://127.0.0.1:8001/.well-known/jwks.json"
   $env:PA_ENTRA_DEV_TOKEN_URL="http://127.0.0.1:8001/token"
   uv run uvicorn project_assistant.main:app
   ```

3. **Microsoft Entra ID (`PA_AUTH_MODE=entra`):** Real OAuth 2.0 Authorization Code + PKCE in the browser (`@azure/msal-browser`, dynamically loaded only in this mode). Configure a single-tenant App Registration with SPA redirect URI `http://127.0.0.1:8000`, exposed API scope `api://<client-id>/access_as_user`, v2.0 access tokens (`requestedAccessTokenVersion: 2`), and App Roles `mitarbeiter` and `projektleitung`. Then set in `.env`:

   ```dotenv
   PA_AUTH_MODE=entra
   PA_ENTRA_TENANT_ID=<your-tenant-id>
   PA_ENTRA_CLIENT_ID=<your-client-id>
   ```

In `entra` mode, `X-Demo-Role` is completely ignored. FastAPI fetches and caches public signing keys from the JWKS endpoint (with a refresh cooldown on unknown `kid`s), verifies `RS256`, `iss`, `aud`, `exp`, `nbf`, and `scp`, and fails closed with `401` (invalid/missing token) or `403` (valid user without an assigned App Role).

## Design decisions

- **Provider-independent LLM & auth layers.** Both LLM access (`LLMClient`) and JWT verification (`TokenVerifier`) sit behind small Python protocols, and tests use fakes or ephemeral RSA-2048 keys. In `entra` mode, the exact same `JwksTokenVerifier` runs against both real Microsoft Entra ID and `scripts/mock_oidc.py` with zero mock branches in production code.
- **Retrieval.** Heading-aware chunking keeps tables whole, and every chunk starts with a context header (title, type, document ID, revision, project). Superseded revisions stay indexed but are filtered out by default.
- **Embedding model chosen by measurement.** `bge-m3` separated two near-identical test reports (strand A and B) better than `nomic-embed-text` in a small comparison script (`scripts/embedding_check.py`).
- **Citations vs. sources.** The UI shows the documents the answer actually cites as sources. Other retrieved documents are collapsed. Citations of documents that were never retrieved are logged and ignored.
- **Abstention.** If nothing is retrieved, the model is not called. If the tool results do not support an answer, the agent must say so with a fixed sentence, which the evaluation checks.
- **Notes on local models.** Larger models that did well in benchmarks did not fit into 27 GB of RAM next to the embedding model. Reasoning-distilled models were slow and leaked template tokens such as `</think>` into answers.

## Security layers

| Layer | Where | Guards against |
|---|---|---|
| Entra ID / OIDC JWT verification & App Roles RBAC | `auth.py` on `/chat`, `/chat/stream`, `/agent/stream`, `/me` | forged/expired tokens (`RS256` pinned, `iss`/`aud`/`scp` verified, async JWKS cache with key rotation & cooldown), unassigned users (fail-closed `403`), and `X-Demo-Role` header spoofing (ignored in `entra` mode) |
| Role clearance and current-revision filter | inside the vector query | confidential documents entering the context; the prompt is never used for access control |
| Role bound by the server | agent tools are built per request | the model choosing its own role |
| SELECT-only SQL | `sql_tool.py`: statement check, read-only connection, authorizer allow-list, one statement, row limit, timeout | writes, `ATTACH`/`PRAGMA`, runaway queries |
| Context is data | system prompt and a structural test | instructions hidden in documents (model behaviour is not covered by the evaluation yet) |
| Generic client errors | both streaming endpoints | leaking internal error details |

## Evaluation

Two checks, both under `evals/`:

- `evals/retrieval_eval.py`: does retrieval return the right documents, and none that are forbidden for a role?
- `evals/answer_eval.py`: 13 questions (document, SQL, combined, outdated revision, permission, unanswerable), 3 runs each, for both modes. The checks are deterministic: expected and forbidden text, numbers (German and English number formats; expected values are computed from the database), cited sources and forbidden sources.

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
uv run python -m evals.retrieval_eval                                          # needs the index and the embedding model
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
- The evaluation is small (13 questions) and uses synthetic data and string-based checks.

## Project layout

```
src/project_assistant/    app code: auth.py, agent.py, sql_tool.py, llm.py, main.py, rag/, static/ (UI + MSAL.js)
data/                     synthetic corpus (docs/), database seed data (sql/), schema.sql, facts.yaml
scripts/                  ingest.py, build_db.py, seed_data.py, generate_docs.py, mock_oidc.py, run_agent.py, diagnostics
evals/                    questions.yaml, retrieval and answer evaluation, RESULTS.md
tests/                    offline tests with fake LLM, fake vector store, scripted fake chat model, and ephemeral RSA JWTs
```

`data/facts.yaml` is the ground truth: documents and database rows are generated from it, so every expected answer is known.

Diagnostic scripts: `benchmark.py` (model speed and tool calls), `smoke_llm.py` (output format reliability), `embedding_check.py`, `probe_tools.py` and `raw_stream.py` (model behaviour), `search.py` (retrieval from the command line), `try_sql.py` (the read-only SQL tool), `chroma_smoke.py`, `probe_q03.py`.
