import sqlite3
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from project_assistant.auth import Role

SQL_EVIDENCE_MAX_PREVIEW_ROWS = 20

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}

# Mirrors ROLE_CLEARANCE in rag/retrieval.py: financial columns are restricted
# to projektleitung at the SQLite authorizer boundary (never via prompt prose).
ROLE_DENIED_COLUMNS: dict[Role, frozenset[tuple[str, str]]] = {
    "mitarbeiter": frozenset(
        {
            ("projekte", "budget_eur"),
            ("material", "kosten_eur"),
        }
    ),
    "projektleitung": frozenset(),
}

_DENIED_SYSTEM_TABLES = frozenset(
    {
        "sqlite_master",
        "sqlite_schema",
        "sqlite_temp_master",
        "sqlite_temp_schema",
    }
)

ACCESS_DENIED_MESSAGE = (
    "Access denied: your role cannot access requested financial columns."
)
SYSTEM_TABLE_DENIED_MESSAGE = (
    "Access denied: reading SQLite system tables is not permitted."
)


class SqlToolError(Exception):
    """A query was rejected or failed. The message is safe to show to the LLM."""


class SqlAccessDeniedError(SqlToolError):
    """A query was rejected by the SQLite authorizer (column, schema, or disallowed action)."""


class _AuthorizerState(BaseModel):
    blocked_targets: list[tuple[str, str]] = Field(default_factory=list)
    blocked_actions: list[int] = Field(default_factory=list)


class QueryResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool


class SqlEvidence(BaseModel):
    """Structured proof of one SQL execution for SSE provenance and auditing."""

    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    denied: bool = False
    error: str | None = None

    @classmethod
    def from_result(cls, sql: str, result: QueryResult) -> "SqlEvidence":
        preview = result.rows[:SQL_EVIDENCE_MAX_PREVIEW_ROWS]
        return cls(
            sql=sql,
            columns=list(result.columns),
            rows=preview,
            row_count=len(result.rows),
            truncated=result.truncated
            or len(result.rows) > SQL_EVIDENCE_MAX_PREVIEW_ROWS,
        )


def make_authorizer(
    role: Role,
) -> tuple[
    Callable[[int, str | None, str | None, str | None, str | None], int],
    _AuthorizerState,
]:
    """Build a per-request SQLite authorizer enforcing action and column RBAC."""
    if role not in ROLE_DENIED_COLUMNS:
        raise ValueError(f"Unknown role: {role}")

    denied_for_role = ROLE_DENIED_COLUMNS[role]
    state = _AuthorizerState()

    def _authorize(
        action: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        source: str | None,
    ) -> int:
        if action not in _ALLOWED_ACTIONS:
            state.blocked_actions.append(action)
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            table = (arg1 or "").lower()
            column = (arg2 or "").lower()
            if table in _DENIED_SYSTEM_TABLES:
                state.blocked_targets.append((table, column))
                return sqlite3.SQLITE_DENY
            if (table, column) in denied_for_role:
                state.blocked_targets.append((table, column))
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return _authorize, state


def authorizer(action, arg1, arg2, db_name, source) -> int:
    """Default least-privilege authorizer (equivalent to mitarbeiter role)."""
    callback, _ = make_authorizer("mitarbeiter")
    return callback(action, arg1, arg2, db_name, source)


def run_query(
    sql: str,
    *,
    db_path: Path,
    role: Role = "mitarbeiter",
    max_rows: int = 50,
    timeout_s: float = 2.0,
) -> QueryResult:
    if role not in ROLE_DENIED_COLUMNS:
        raise ValueError(f"Unknown role: {role}")

    statement = sql.strip().rstrip(";").strip()
    if not statement.lower().startswith(("select", "with")):
        raise SqlToolError("Only SELECT queries are allowed.")

    auth_callback, auth_state = make_authorizer(role)

    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.set_authorizer(auth_callback)
        deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            cursor = conn.execute(statement)
            fetched = cursor.fetchmany(max_rows + 1)
        except sqlite3.Error as exc:
            if auth_state.blocked_targets:
                if any(t in _DENIED_SYSTEM_TABLES for t, _ in auth_state.blocked_targets):
                    raise SqlAccessDeniedError(SYSTEM_TABLE_DENIED_MESSAGE) from exc
                raise SqlAccessDeniedError(ACCESS_DENIED_MESSAGE) from exc
            if auth_state.blocked_actions:
                raise SqlAccessDeniedError(f"Query failed: {exc}") from exc
            raise SqlToolError(f"Query failed: {exc}") from exc
        columns = [column[0] for column in cursor.description or ()]
    finally:
        conn.close()

    return QueryResult(
        columns=columns,
        rows=[list(row) for row in fetched[:max_rows]],
        truncated=len(fetched) > max_rows,
    )


@lru_cache(maxsize=32)
def _introspect_schema_cached(
    resolved_path: str, mtime_ns: int, role: Role
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    denied_for_role = ROLE_DENIED_COLUMNS[role]
    conn = sqlite3.connect(f"{Path(resolved_path).as_uri()}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY rowid"
            ).fetchall()
        ]
        schema: list[tuple[str, tuple[str, ...]]] = []
        for table in tables:
            quoted = table.replace('"', '""')
            rows = conn.execute(f'PRAGMA table_info("{quoted}")').fetchall()
            visible_cols = tuple(
                str(col[1])
                for col in rows
                if (table.lower(), str(col[1]).lower()) not in denied_for_role
            )
            if visible_cols:
                schema.append((table, visible_cols))
        return tuple(schema)
    finally:
        conn.close()


def introspect_schema(db_path: Path, role: Role) -> list[tuple[str, list[str]]]:
    """Return role-filtered (table, columns) metadata from SQLite, cached by mtime.

    Returns an empty list if db_path does not exist (e.g. offline unit tests).
    """
    if role not in ROLE_DENIED_COLUMNS:
        raise ValueError(f"Unknown role: {role}")
    if not db_path.exists():
        return []
    resolved = db_path.resolve()
    cached = _introspect_schema_cached(str(resolved), resolved.stat().st_mtime_ns, role)
    return [(table, list(cols)) for table, cols in cached]
