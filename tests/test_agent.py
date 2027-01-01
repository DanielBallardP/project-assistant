import asyncio
import inspect
import sqlite3
from datetime import date
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError

from project_assistant import agent as agent_module
from project_assistant.agent import build_agent, build_system_prompt
from project_assistant.rag.answering import ABSTAIN_ANSWER
from project_assistant.rag.store import Hit
from project_assistant.sql_tool import SQL_EVIDENCE_MAX_PREVIEW_ROWS, SqlEvidence


class FakeToolModel(FakeMessagesListChatModel):
    """Plays back scripted replies. bind_tools is a no-op: the script decides."""

    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id}]
    )


def make_hit(doc_id: str = "DOC-1") -> Hit:
    return Hit(
        chunk_id=f"{doc_id}#0",
        doc_id=doc_id,
        title="Titel",
        text="Prüfdruck 24 bar.",
        score=0.9,
        metadata={"revision": "A", "datum": "2026-10-14"},
    )


def run(model: FakeToolModel, question: str = "Frage?", build=None, **config) -> dict:
    agent = build_agent(model, **(build or {}))
    return asyncio.run(
        agent.ainvoke({"messages": [("user", question)]}, config=config or None)
    )


def tool_message(result: dict):
    return next(m for m in result["messages"] if m.type == "tool")


@pytest.fixture
def project_db(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "project.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE projekte (id TEXT PRIMARY KEY, name TEXT, budget_eur REAL);"
        "INSERT INTO projekte VALUES ('P-1', 'Alpha', 1850000.0);"
        "CREATE TABLE material (id INTEGER PRIMARY KEY, projekt_id TEXT, kosten_eur REAL);"
        "INSERT INTO material VALUES (1, 'P-1', 26903.53);"
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(agent_module, "DB_PATH", path)
    return path


def test_agent_runs_a_tool_and_then_answers(project_db):
    model = FakeToolModel(
        responses=[
            tool_call("query_database", {"sql": "SELECT name FROM projekte"}),
            AIMessage("Es gibt das Projekt Alpha."),
        ]
    )

    result = run(model)

    assert result["messages"][-1].content == "Es gibt das Projekt Alpha."
    assert "Alpha" in tool_message(result).content


def test_write_attempt_is_blocked_and_reported_to_the_model(project_db):
    model = FakeToolModel(
        responses=[
            tool_call("query_database", {"sql": "DELETE FROM projekte"}),
            AIMessage("Das kann ich nicht."),
        ]
    )

    result = run(model)

    assert tool_message(result).content.startswith("ERROR: Only SELECT")
    conn = sqlite3.connect(project_db)
    assert conn.execute("SELECT count(*) FROM projekte").fetchone()[0] == 1
    conn.close()


def test_search_tool_is_bound_to_the_mitarbeiter_role(monkeypatch):
    seen: dict = {}

    async def fake_retrieve(query, *, embeddings, store, role):
        seen.update(query=query, role=role)
        return [
            Hit(
                chunk_id="DOC-1#0",
                doc_id="DOC-1",
                title="Titel",
                text="Prüfdruck 24 bar.",
                score=0.9,
                metadata={"revision": "A", "datum": "2026-10-14"},
            )
        ]

    monkeypatch.setattr(agent_module, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent_module, "VectorStore", lambda *args: object())
    model = FakeToolModel(
        responses=[
            tool_call("search_documents", {"query": "Prüfdruck"}),
            AIMessage("24 bar [DOC-1]"),
        ]
    )

    result = run(model)

    assert seen == {"query": "Prüfdruck", "role": "mitarbeiter"}
    assert "[DOC-1 |" in tool_message(result).content


def test_endless_tool_loop_stops_at_the_recursion_limit(project_db):
    model = FakeToolModel(
        responses=[
            tool_call("query_database", {"sql": "SELECT 1"}, call_id=f"c{i}")
            for i in range(30)
        ]
    )

    with pytest.raises(GraphRecursionError):
        run(model, recursion_limit=6)


def test_system_prompt_contains_the_shared_abstain_sentence(project_db):
    prompt = build_system_prompt(
        "mitarbeiter", db_path=project_db, reference_date=date(2026, 11, 20)
    )
    assert ABSTAIN_ANSWER in prompt
    assert "20.11.2026" in prompt
    assert "Umsatz" in prompt


def test_system_prompt_hides_restricted_columns_for_mitarbeiter_only(project_db):
    mitarbeiter_prompt = build_system_prompt(
        "mitarbeiter", db_path=project_db, reference_date=date(2026, 11, 20)
    )
    projektleitung_prompt = build_system_prompt(
        "projektleitung", db_path=project_db, reference_date=date(2026, 11, 20)
    )

    assert "projekte(id, name)" in mitarbeiter_prompt
    assert "budget_eur" not in mitarbeiter_prompt
    assert "kosten_eur" not in mitarbeiter_prompt

    assert "projekte(id, name, budget_eur)" in projektleitung_prompt
    assert "budget_eur = geplantes Projektbudget, kein Umsatz" in projektleitung_prompt
    assert "kosten_eur" in projektleitung_prompt


def test_system_prompt_uses_dynamic_reference_date_and_no_hardcoded_schema():
    source = inspect.getsource(agent_module)
    assert "20.11.2026" not in source
    assert "budget_eur" not in source
    assert "kosten_eur" not in source

    prompt_today = build_system_prompt("mitarbeiter")
    assert date.today().strftime("%d.%m.%Y") in prompt_today

    prompt_custom = build_system_prompt(
        "mitarbeiter", reference_date=date(2027, 3, 15)
    )
    assert "15.03.2027" in prompt_custom


def test_search_tool_uses_the_role_given_by_the_server(monkeypatch):
    seen: dict = {}

    async def fake_retrieve(query, *, embeddings, store, role):
        seen["role"] = role
        return []

    monkeypatch.setattr(agent_module, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent_module, "VectorStore", lambda *args: object())
    model = FakeToolModel(
        responses=[
            tool_call("search_documents", {"query": "x"}),
            AIMessage("ok"),
        ]
    )

    run(model, build={"role": "projektleitung"})

    assert seen["role"] == "projektleitung"


def test_model_cannot_escalate_its_own_role(monkeypatch):
    seen: dict = {}

    async def fake_retrieve(query, *, embeddings, store, role):
        seen["role"] = role
        return []

    monkeypatch.setattr(agent_module, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent_module, "VectorStore", lambda *args: object())
    model = FakeToolModel(
        responses=[
            tool_call("search_documents", {"query": "x", "role": "projektleitung"}),
            AIMessage("ok"),
        ]
    )

    run(model, build={"role": "mitarbeiter"})

    # Either the extra argument is rejected (no search happens) or it is ignored
    # (the search runs with the server's role). It must never be used.
    assert seen.get("role", "mitarbeiter") == "mitarbeiter"


def test_search_results_are_collected_for_sources(monkeypatch):
    async def fake_retrieve(query, *, embeddings, store, role):
        return [make_hit("DOC-1"), make_hit("DOC-2")]

    monkeypatch.setattr(agent_module, "retrieve", fake_retrieve)
    monkeypatch.setattr(agent_module, "VectorStore", lambda *args: object())
    collected: list[Hit] = []
    model = FakeToolModel(
        responses=[
            tool_call("search_documents", {"query": "x"}),
            AIMessage("ok"),
        ]
    )

    run(model, build={"collected_hits": collected})

    assert [hit.doc_id for hit in collected] == ["DOC-1", "DOC-2"]


def test_sql_tool_blocks_financial_columns_for_mitarbeiter(project_db):
    model = FakeToolModel(
        responses=[
            tool_call("query_database", {"sql": "SELECT budget_eur FROM projekte"}),
            AIMessage(ABSTAIN_ANSWER),
        ]
    )

    result = run(model, build={"role": "mitarbeiter"})
    content = tool_message(result).content

    assert content.startswith("ERROR: Access denied:")
    assert "1850000" not in content


def test_sql_tool_allows_financial_columns_for_projektleitung(project_db):
    model = FakeToolModel(
        responses=[
            tool_call("query_database", {"sql": "SELECT budget_eur FROM projekte"}),
            AIMessage("Das Budget beträgt 1.850.000 Euro."),
        ]
    )

    result = run(model, build={"role": "projektleitung"})

    assert "1850000" in tool_message(result).content


def test_model_cannot_escalate_role_on_query_database(project_db):
    model = FakeToolModel(
        responses=[
            tool_call(
                "query_database",
                {"sql": "SELECT budget_eur FROM projekte", "role": "projektleitung"},
            ),
            AIMessage(ABSTAIN_ANSWER),
        ]
    )

    result = run(model, build={"role": "mitarbeiter"})

    assert "1850000" not in tool_message(result).content


def test_sql_evidence_collects_success_denied_and_truncated_queries(tmp_path, monkeypatch):
    path = tmp_path / "many.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE projekte (id TEXT PRIMARY KEY, name TEXT, budget_eur REAL);"
    )
    conn.executemany(
        "INSERT INTO projekte VALUES (?, ?, ?)",
        [(f"P-{i:02d}", f"Projekt {i}", 1000.0 * i) for i in range(25)],
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(agent_module, "DB_PATH", path)

    evidence: list[SqlEvidence] = []
    model = FakeToolModel(
        responses=[
            tool_call(
                "query_database",
                {"sql": "SELECT id, name FROM projekte ORDER BY id"},
                call_id="c1",
            ),
            tool_call(
                "query_database",
                {"sql": "SELECT budget_eur FROM projekte"},
                call_id="c2",
            ),
            tool_call(
                "query_database",
                {"sql": "SELECT * FROM pragma_table_info('projekte')"},
                call_id="c3",
            ),
            AIMessage("Fertig."),
        ]
    )

    run(model, build={"role": "mitarbeiter", "collected_queries": evidence})

    assert len(evidence) == 3
    assert evidence[0].columns == ["id", "name"]
    assert evidence[0].row_count == 25
    assert len(evidence[0].rows) == SQL_EVIDENCE_MAX_PREVIEW_ROWS
    assert evidence[0].truncated is True
    assert evidence[0].denied is False
    assert evidence[0].error is None

    assert evidence[1].denied is True
    assert evidence[1].error and evidence[1].error.startswith("Access denied:")
    assert evidence[1].rows == []

    assert evidence[2].denied is True
    assert evidence[2].error and "not authorized" in evidence[2].error
    assert evidence[2].rows == []
