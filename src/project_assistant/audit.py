"""Structured per-request audit logging for RAG and agent requests."""

import logging
import sys
import threading
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Protocol

from fastapi import Depends
from pydantic import BaseModel, Field

from project_assistant.auth import Role
from project_assistant.config import Settings, get_settings

logger = logging.getLogger(__name__)
audit_event_logger = logging.getLogger("project_assistant.audit")


def _configure_audit_event_logger() -> None:
    """Ensure structured JSON audit lines emit once at INFO to stdout (e.g. Cloud Run)."""
    audit_event_logger.setLevel(logging.INFO)
    audit_event_logger.propagate = False
    if not audit_event_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        audit_event_logger.addHandler(handler)


_configure_audit_event_logger()


class AuditSqlQuery(BaseModel):
    sql: str
    row_count: int = 0
    truncated: bool = False
    denied: bool = False
    error: str | None = None


class AuditRecord(BaseModel):
    request_id: str
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    auth_mode: Literal["demo", "entra"]
    subject: str
    role: Role
    mode: Literal["rag", "agent"]
    model: str
    search_mode: str
    latency_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    unknown_doc_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    sql_queries: list[AuditSqlQuery] = Field(default_factory=list)
    status: Literal["ok", "recursion_limit", "error"]


class AuditLogger(Protocol):
    def record(self, event: AuditRecord) -> None: ...


class StructuredAuditLogger:
    """Emits one JSON audit line per request to the audit logger and optional JSONL file."""

    def __init__(self, log_path: Path | None = None) -> None:
        self._log_path = log_path
        self._lock = threading.Lock()

    def record(self, event: AuditRecord) -> None:
        payload = event.model_dump_json()
        audit_event_logger.info(payload)

        if self._log_path is None:
            return

        try:
            with self._lock:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as handle:
                    handle.write(payload + "\n")
        except OSError:
            logger.warning(
                "Failed to append audit record to %s", self._log_path, exc_info=True
            )


@lru_cache(maxsize=4)
def _cached_audit_logger(audit_log_path: str) -> StructuredAuditLogger:
    path = Path(audit_log_path) if audit_log_path else None
    return StructuredAuditLogger(log_path=path)


def get_audit_logger(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuditLogger:
    return _cached_audit_logger(settings.audit_log_path)
