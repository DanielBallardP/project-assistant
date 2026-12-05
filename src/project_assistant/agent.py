import asyncio
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from project_assistant.config import get_settings
from project_assistant.llm import get_embedding_client
from project_assistant.rag.answering import ABSTAIN_ANSWER, build_context
from project_assistant.rag.retrieval import retrieve
from project_assistant.rag.store import VectorStore
from project_assistant.sql_tool import QueryResult, SqlToolError, run_query

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "project.db"

SYSTEM = (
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
    "zum Beispiel [PP-2041-A]. Stichtag für Datumsfragen ist der 20.11.2026. "
    "Beantworte nur, was Werkzeugergebnisse ausdrücklich belegen. "
    "Es gibt keine Daten zu Umsatz, Gewinn, Rechnungen oder Mitarbeiterzahlen. "
    "Ein Projektbudget ist kein Umsatz. "
    "Wenn die Ergebnisse keinen Teil der Frage beantworten, antworte exakt: "
    f'"{ABSTAIN_ANSWER}" '
    "Beantworten sie nur einen Teil der Frage, beantworte den belegten Teil "
    "und nenne, was fehlt. "
    "Wenn du Stunden und Material kombinierst, aggregiere jede Tabelle "
    "getrennt (Unterabfragen) und verbinde nie beide Tabellen direkt per JOIN, "
    "sonst werden die Summen vervielfacht.\n\n"
    "Datenbank (SQLite, Datumsangaben sind Text im Format YYYY-MM-DD):\n"
    "kunden(id, name, ort)\n"
    "projekte(id, name, kunde_id, status, projektleiter, start_datum, "
    "ende_geplant, budget_eur)  -- budget_eur = geplantes Projektbudget, kein Umsatz\n"
    "stunden(id, projekt_id, mitarbeiter, datum, stunden, taetigkeit)\n"
    "material(id, projekt_id, bezeichnung, menge, einheit, kosten_eur, lieferant)\n"
    "offene_punkte(id, projekt_id, beschreibung, prioritaet, status, "
    "faellig_am, verantwortlich)"
)


def format_result(result: QueryResult) -> str:
    lines = [" | ".join(result.columns)]
    lines += [
        " | ".join("NULL" if value is None else str(value) for value in row)
        for row in result.rows
    ]
    if result.truncated:
        lines.append("... (truncated)")
    return "\n".join(lines)


@tool
async def search_documents(query: str) -> str:
    """Search the project documents (test reports, work procedure specifications,
    quality manuals). Use for questions about procedures, test results, weld
    seams, pressures and revisions. The query should be in German."""
    settings = get_settings()
    store = VectorStore(
        settings.chroma_path, settings.collection_name, settings.embedding_model
    )
    hits = await retrieve(
        query, embeddings=get_embedding_client(), store=store, role="mitarbeiter"
    )
    return build_context(hits) or "No documents found."


@tool
async def query_database(sql: str) -> str:
    """Run ONE read-only SQLite SELECT query on the project database (customers,
    projects, booked hours, material, open items). Use for numbers, sums and lists."""
    try:
        result = await asyncio.to_thread(run_query, sql, db_path=DB_PATH)
    except SqlToolError as exc:
        return f"ERROR: {exc}"  # the model can read this and correct itself
    return format_result(result)


TOOLS = [search_documents, query_database]


def build_agent(llm: BaseChatModel | None = None):
    """Build the graph: agent -> (tools -> agent)* -> end."""
    if llm is None:
        settings = get_settings()
        llm = ChatOpenAI(
            base_url=settings.llm_base_url,
            api_key="not-needed",
            model=settings.llm_model,
            timeout=600,
        )
    llm_with_tools = llm.bind_tools(TOOLS)

    async def agent(state: MessagesState) -> dict:
        reply = await llm_with_tools.ainvoke([SystemMessage(SYSTEM), *state["messages"]])
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()
