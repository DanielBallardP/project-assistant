import asyncio
import inspect
from collections.abc import Callable
from datetime import date
from functools import lru_cache
from pathlib import Path

import yaml
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from project_assistant.auth import Role
from project_assistant.config import get_settings
from project_assistant.llm import EmbeddingClient, get_embedding_client
from project_assistant.rag.answering import ABSTAIN_ANSWER, build_context
from project_assistant.rag.retrieval import retrieve
from project_assistant.rag.store import Hit, SearchMode, VectorStore
from project_assistant.sql_tool import (
    QueryResult,
    SqlAccessDeniedError,
    SqlEvidence,
    SqlToolError,
    introspect_schema,
    run_query,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DB_PATH = DATA_DIR / "project.db"
DOMAIN_CONTEXT_PATH = DATA_DIR / "domain_context.yaml"

_SYSTEM_INSTRUCTIONS = (
    "Du bist der Projektassistent eines Anlagenbau-Unternehmens. "
    "Antworte auf Deutsch und kurz, in Klartext ohne Markdown "
    "(keine Tabellen, keine Sternchen, keine Überschriften). "
    "Nutze Werkzeuge, statt zu raten. "
    "Zahlen und Listen holst du mit query_database, "
    "Verfahren, Prüfergebnisse und Revisionen mit search_documents. "
    "Wenn eine Frage beides braucht, nutze beide Werkzeuge. "
    "Hat die Frage mehrere Teile, prüfe vor der Antwort für jeden Teil, ob die "
    "Werkzeugergebnisse ihn ausdrücklich belegen. Fehlt ein Teil, suche gezielt "
    "erneut (zum Beispiel nach der zuständigen Person oder dem Termin), "
    "bevor du antwortest. "
    "Nenne bei Dokumentwissen die Dokument-ID in eckigen Klammern, "
    "zum Beispiel [PP-2041-A]. "
    "Beantworte nur, was Werkzeugergebnisse ausdrücklich belegen. "
    "Wenn die Ergebnisse keinen Teil der Frage beantworten, antworte exakt: "
    f'"{ABSTAIN_ANSWER}" '
    "Beantworten sie nur einen Teil der Frage, beantworte den belegten Teil "
    "und nenne, was fehlt. "
    "Wenn du Stunden und Material kombinierst, aggregiere jede Tabelle "
    "getrennt (Unterabfragen) und verbinde nie beide Tabellen direkt per JOIN, "
    "sonst werden die Summen vervielfacht."
)


class DomainContext(BaseModel):
    scope_notes: list[str] = Field(default_factory=list)
    column_notes: dict[str, str] = Field(default_factory=dict)


@lru_cache(maxsize=8)
def _load_domain_context_cached(resolved_path: str, mtime_ns: int) -> DomainContext:
    raw = yaml.safe_load(Path(resolved_path).read_text(encoding="utf-8")) or {}
    return DomainContext.model_validate(raw)


def load_domain_context(path: Path | None = None) -> DomainContext:
    if path is None:
        configured = get_settings().domain_context_path
        path = Path(configured) if configured else DOMAIN_CONTEXT_PATH
    if not path.exists():
        return DomainContext()
    resolved = path.resolve()
    return _load_domain_context_cached(str(resolved), resolved.stat().st_mtime_ns)


def build_system_prompt(
    role: Role = "mitarbeiter",
    *,
    db_path: Path | None = None,
    reference_date: date | None = None,
    domain_context_path: Path | None = None,
) -> str:
    """Assemble the agent system prompt dynamically from live config, DB schema, and domain metadata."""
    ref_date = reference_date or get_settings().effective_reference_date
    context = load_domain_context(domain_context_path)
    schema = introspect_schema(db_path or DB_PATH, role)

    parts = [
        _SYSTEM_INSTRUCTIONS,
        f"Stichtag für Datumsfragen ist der {ref_date.strftime('%d.%m.%Y')}.",
    ]
    if context.scope_notes:
        parts.append(" ".join(context.scope_notes))

    prompt = " ".join(parts)
    if schema:
        schema_lines = [
            "Datenbank (SQLite, Datumsangaben sind Text im Format YYYY-MM-DD):"
        ]
        for table, columns in schema:
            notes = [
                f"{col} = {context.column_notes[f'{table}.{col}']}"
                for col in columns
                if f"{table}.{col}" in context.column_notes
            ]
            line = f"{table}({', '.join(columns)})"
            if notes:
                line = f"{line}  -- {'; '.join(notes)}"
            schema_lines.append(line)
        prompt = f"{prompt}\n\n" + "\n".join(schema_lines)

    return prompt


def format_result(result: QueryResult) -> str:
    lines = [" | ".join(result.columns)]
    lines += [
        " | ".join("NULL" if value is None else str(value) for value in row)
        for row in result.rows
    ]
    if result.truncated:
        lines.append("... (truncated)")
    return "\n".join(lines)


def _default_store_factory() -> Callable[[], VectorStore]:
    settings = get_settings()
    return lambda: VectorStore(
        settings.chroma_path, settings.collection_name, settings.embedding_model
    )


def make_tools(
    role: str,
    *,
    embeddings: EmbeddingClient | None = None,
    store_factory: Callable[[], VectorStore] | None = None,
    db_path: Path | None = None,
    collected_hits: list[Hit] | None = None,
    collected_queries: list[SqlEvidence] | None = None,
    search_mode: SearchMode | None = None,
) -> list:
    """Create the two tools for ONE request.

    The role is fixed here, on the server, for BOTH document retrieval and SQL
    queries: the model can never pass or escalate a role. collected_hits
    receives every chunk the document search returns, and collected_queries
    receives structured SQL execution evidence, so the endpoint can stream full
    provenance and write an audit record afterwards.
    """
    embedding_client = embeddings or get_embedding_client()
    make_store = store_factory or _default_store_factory()
    database = db_path or DB_PATH

    @tool
    async def search_documents(query: str) -> str:
        """Search the project documents (test reports, work procedure
        specifications, quality manuals). Use for questions about procedures,
        test results, weld seams, pressures and revisions. The query should be
        in German."""
        retrieve_kwargs: dict[str, object] = {}
        if search_mode is not None:
            params = inspect.signature(retrieve).parameters
            if "search_mode" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                retrieve_kwargs["search_mode"] = search_mode
        hits = await retrieve(
            query,
            embeddings=embedding_client,
            store=make_store(),
            role=role,
            **retrieve_kwargs,
        )
        if collected_hits is not None:
            collected_hits.extend(hits)
        return build_context(hits) or "No documents found."

    @tool
    async def query_database(sql: str) -> str:
        """Run ONE read-only SQLite SELECT query on the project database
        (customers, projects, booked hours, material, open items). Use for
        numbers, sums and lists."""
        try:
            result = await asyncio.to_thread(
                run_query, sql, db_path=database, role=role
            )
        except SqlAccessDeniedError as exc:
            if collected_queries is not None:
                collected_queries.append(
                    SqlEvidence(sql=sql, denied=True, error=str(exc))
                )
            return f"ERROR: {exc}"
        except SqlToolError as exc:
            if collected_queries is not None:
                collected_queries.append(
                    SqlEvidence(sql=sql, denied=False, error=str(exc))
                )
            return f"ERROR: {exc}"  # the model can read this and correct itself
        if collected_queries is not None:
            collected_queries.append(SqlEvidence.from_result(sql, result))
        return format_result(result)

    return [search_documents, query_database]


@lru_cache
def get_chat_model() -> BaseChatModel:
    """Shared chat model for the agent (same reasoning as the other cached clients)."""
    settings = get_settings()
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.llm_api_key,
            timeout=600,
        )

    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        timeout=600,
    )


def build_agent(
    llm: BaseChatModel | None = None,
    role: Role = "mitarbeiter",
    *,
    embeddings: EmbeddingClient | None = None,
    store_factory: Callable[[], VectorStore] | None = None,
    db_path: Path | None = None,
    collected_hits: list[Hit] | None = None,
    collected_queries: list[SqlEvidence] | None = None,
    search_mode: SearchMode | None = None,
    reference_date: date | None = None,
):
    """Build the graph for one request: agent -> (tools -> agent)* -> end."""
    system_prompt = build_system_prompt(
        role,
        db_path=db_path,
        reference_date=reference_date,
    )
    tools = make_tools(
        role,
        embeddings=embeddings,
        store_factory=store_factory,
        db_path=db_path,
        collected_hits=collected_hits,
        collected_queries=collected_queries,
        search_mode=search_mode,
    )
    chat_model = llm if llm is not None else get_chat_model()
    llm_with_tools = chat_model.bind_tools(tools)

    async def agent(state: MessagesState) -> dict:
        reply = await llm_with_tools.ainvoke(
            [SystemMessage(system_prompt), *state["messages"]]
        )
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()
