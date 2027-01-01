import io
import json
import logging
from pathlib import Path

from project_assistant.audit import (
    AuditRecord,
    AuditSqlQuery,
    StructuredAuditLogger,
    audit_event_logger,
)


def _sample_record(**overrides) -> AuditRecord:
    defaults = {
        "request_id": "req-123",
        "auth_mode": "entra",
        "subject": "oid-peter",
        "role": "mitarbeiter",
        "mode": "agent",
        "model": "test-model",
        "search_mode": "hybrid",
        "latency_s": 0.42,
        "retrieved_doc_ids": ["PP-2041-A"],
        "cited_doc_ids": ["PP-2041-A"],
        "unknown_doc_ids": [],
        "abstained": False,
        "sql_queries": [
            AuditSqlQuery(
                sql="SELECT COUNT(*) FROM projekte",
                row_count=1,
                truncated=False,
                denied=False,
            )
        ],
        "status": "ok",
    }
    defaults.update(overrides)
    return AuditRecord(**defaults)


def test_structured_audit_logger_emits_json_to_logger_and_jsonl_file(
    tmp_path: Path, monkeypatch
):
    log_file = tmp_path / "logs" / "audit.jsonl"
    audit_logger = StructuredAuditLogger(log_path=log_file)
    record = _sample_record()
    buf = io.StringIO()
    monkeypatch.setattr(audit_event_logger.handlers[0], "stream", buf)

    audit_logger.record(record)

    stdout_lines = buf.getvalue().splitlines()
    assert len(stdout_lines) == 1
    logged = json.loads(stdout_lines[0])
    assert logged["request_id"] == "req-123"
    assert logged["subject"] == "oid-peter"
    assert logged["role"] == "mitarbeiter"
    assert logged["sql_queries"][0]["sql"] == "SELECT COUNT(*) FROM projekte"
    assert logged["status"] == "ok"

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == logged


def test_structured_audit_logger_without_file_does_not_propagate_to_root(monkeypatch):
    audit_logger = StructuredAuditLogger(log_path=None)
    buf = io.StringIO()
    monkeypatch.setattr(audit_event_logger.handlers[0], "stream", buf)

    root_records: list[logging.LogRecord] = []

    class _RootCapture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            root_records.append(record)

    root_logger = logging.getLogger()
    capture = _RootCapture(level=logging.INFO)
    root_logger.addHandler(capture)
    try:
        audit_logger.record(_sample_record(mode="rag", sql_queries=[]))
    finally:
        root_logger.removeHandler(capture)

    # propagate=False prevents duplicate lines if a root logger handler is attached.
    assert root_records == []
    stdout_lines = buf.getvalue().splitlines()
    assert len(stdout_lines) == 1
    parsed = json.loads(stdout_lines[0])
    assert parsed["mode"] == "rag"
    assert parsed["sql_queries"] == []


def test_audit_event_logger_is_enabled_at_info_with_non_propagating_json_stdout_handler():
    assert audit_event_logger.isEnabledFor(logging.INFO)
    assert audit_event_logger.propagate is False
    assert len(audit_event_logger.handlers) >= 1
    formatter = audit_event_logger.handlers[0].formatter
    assert formatter is not None
    assert formatter._fmt == "%(message)s"
