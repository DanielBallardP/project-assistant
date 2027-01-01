import sqlite3
from pathlib import Path

import pytest

from project_assistant.sql_tool import (
    ACCESS_DENIED_MESSAGE,
    SqlAccessDeniedError,
    SqlToolError,
    introspect_schema,
    run_query,
)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE projekte (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            budget_eur REAL NOT NULL
        );
        INSERT INTO projekte VALUES
            ('P-1', 'Alpha', 1850000.0),
            ('P-2', 'Beta', 2400000.0),
            ('P-3', 'Gamma', 620000.0);
        CREATE TABLE material (
            id INTEGER PRIMARY KEY,
            projekt_id TEXT NOT NULL,
            bezeichnung TEXT NOT NULL,
            kosten_eur REAL NOT NULL
        );
        INSERT INTO material VALUES
            (1, 'P-1', 'Edelstahlrohr', 1476.29),
            (2, 'P-2', 'Flansch', 3689.29);
        """
    )
    conn.commit()
    conn.close()
    return path


def count_projects(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT count(*) FROM projekte").fetchone()[0]
    finally:
        conn.close()


def test_returns_columns_and_rows(db_path):
    result = run_query("SELECT id, name FROM projekte ORDER BY id", db_path=db_path)

    assert result.columns == ["id", "name"]
    assert result.rows == [["P-1", "Alpha"], ["P-2", "Beta"], ["P-3", "Gamma"]]
    assert result.truncated is False


def test_accepts_cte_and_trailing_semicolon(db_path):
    result = run_query(
        "WITH p AS (SELECT id FROM projekte) SELECT count(*) FROM p;", db_path=db_path
    )

    assert result.rows == [[3]]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM projekte",
        "UPDATE projekte SET name = 'x'",
        "INSERT INTO projekte VALUES ('P-9', 'Neu')",
        "DROP TABLE projekte",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA table_info(projekte)",
    ],
)
def test_rejects_statements_that_are_not_select(db_path, sql):
    with pytest.raises(SqlToolError, match="Only SELECT"):
        run_query(sql, db_path=db_path)

    assert count_projects(db_path) == 3


def test_database_blocks_a_write_hidden_inside_a_cte(db_path):
    with pytest.raises(SqlAccessDeniedError, match="not authorized"):
        run_query("WITH x AS (SELECT 1) DELETE FROM projekte", db_path=db_path)

    assert count_projects(db_path) == 3


def test_database_blocks_pragma_functions_inside_select(db_path):
    with pytest.raises(SqlAccessDeniedError, match="not authorized"):
        run_query("SELECT * FROM pragma_table_info('projekte')", db_path=db_path)


def test_rejects_multiple_statements(db_path):
    with pytest.raises(SqlToolError):
        run_query("SELECT 1; DROP TABLE projekte", db_path=db_path)

    assert count_projects(db_path) == 3


def test_truncates_at_max_rows(db_path):
    result = run_query("SELECT id FROM projekte", db_path=db_path, max_rows=2)

    assert len(result.rows) == 2
    assert result.truncated is True


def test_exactly_max_rows_is_not_truncated(db_path):
    result = run_query("SELECT id FROM projekte", db_path=db_path, max_rows=3)

    assert len(result.rows) == 3
    assert result.truncated is False


def test_aborts_runaway_query(db_path):
    runaway = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT count(*) FROM c"
    )

    with pytest.raises(SqlToolError, match="interrupted"):
        run_query(runaway, db_path=db_path, timeout_s=0.2)


def test_sql_errors_are_reported_so_the_llm_can_correct_itself(db_path):
    with pytest.raises(SqlToolError, match="no such column"):
        run_query("SELECT nope FROM projekte", db_path=db_path)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT budget_eur FROM projekte",
        "SELECT * FROM projekte",
        "SELECT id FROM projekte WHERE budget_eur > 1000000",
        "SELECT id FROM projekte ORDER BY budget_eur DESC",
        "SELECT SUM(kosten_eur) FROM material",
        "SELECT * FROM material",
        "SELECT id FROM material WHERE kosten_eur > 500",
        "WITH m AS (SELECT kosten_eur FROM material) SELECT * FROM m",
    ],
)
def test_mitarbeiter_is_blocked_from_financial_columns(db_path, sql):
    with pytest.raises(SqlAccessDeniedError, match=ACCESS_DENIED_MESSAGE):
        run_query(sql, db_path=db_path, role="mitarbeiter")


def test_mitarbeiter_can_query_non_financial_columns(db_path):
    projects = run_query(
        "SELECT id, name FROM projekte ORDER BY id", db_path=db_path, role="mitarbeiter"
    )
    materials = run_query(
        "SELECT id, projekt_id, bezeichnung FROM material ORDER BY id",
        db_path=db_path,
        role="mitarbeiter",
    )

    assert projects.rows == [["P-1", "Alpha"], ["P-2", "Beta"], ["P-3", "Gamma"]]
    assert materials.rows == [[1, "P-1", "Edelstahlrohr"], [2, "P-2", "Flansch"]]


def test_projektleitung_can_query_financial_columns(db_path):
    budget = run_query(
        "SELECT id, budget_eur FROM projekte WHERE id = 'P-1'",
        db_path=db_path,
        role="projektleitung",
    )
    costs = run_query(
        "SELECT SUM(kosten_eur) FROM material",
        db_path=db_path,
        role="projektleitung",
    )

    assert budget.rows == [["P-1", 1850000.0]]
    assert costs.rows == [[pytest.approx(5165.58)]]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT sql FROM sqlite_master",
        "SELECT name FROM sqlite_schema",
    ],
)
def test_system_schema_tables_are_blocked_for_all_roles(db_path, sql):
    for role in ("mitarbeiter", "projektleitung"):
        with pytest.raises(SqlAccessDeniedError, match="Access denied"):
            run_query(sql, db_path=db_path, role=role)


def test_unknown_role_is_rejected_before_querying(db_path):
    with pytest.raises(ValueError, match="Unknown role"):
        run_query("SELECT id FROM projekte", db_path=db_path, role="admin")  # type: ignore[arg-type]


def test_introspect_schema_filters_restricted_columns_by_role(db_path):
    mitarbeiter_schema = dict(introspect_schema(db_path, "mitarbeiter"))
    projektleitung_schema = dict(introspect_schema(db_path, "projektleitung"))

    assert mitarbeiter_schema == {
        "projekte": ["id", "name"],
        "material": ["id", "projekt_id", "bezeichnung"],
    }
    assert projektleitung_schema == {
        "projekte": ["id", "name", "budget_eur"],
        "material": ["id", "projekt_id", "bezeichnung", "kosten_eur"],
    }


def test_introspect_schema_returns_empty_when_db_missing(tmp_path):
    assert introspect_schema(tmp_path / "does_not_exist.db", "mitarbeiter") == []


def test_introspect_schema_adapts_when_database_changes(db_path):
    import os

    assert "kunden" not in dict(introspect_schema(db_path, "mitarbeiter"))

    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE kunden (id INTEGER PRIMARY KEY, name TEXT)")
    conn.commit()
    conn.close()
    # Bump mtime explicitly so fast filesystems observe a distinct mtime_ns.
    stat = db_path.stat()
    os.utime(db_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    updated = dict(introspect_schema(db_path, "mitarbeiter"))
    assert updated["kunden"] == ["id", "name"]
