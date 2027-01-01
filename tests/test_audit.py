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
    tmp_path: Path, caplog
):
    log_file = tmp_path / "logs" / "audit.jsonl"
    audit_logger = StructuredAuditLogger(log_path=log_file)
    record = _sample_record()

    with caplog.at_level(logging.INFO, logger="project_assistant.audit"):
        audit_logger.record(record)

    assert len(caplog.records) == 1
    logged = json.loads(caplog.records[0].message)
    assert logged["request_id"] == "req-123"
    assert logged["subject"] == "oid-peter"
    assert logged["role"] == "mitarbeiter"
    assert logged["sql_queries"][0]["sql"] == "SELECT COUNT(*) FROM projekte"
    assert logged["status"] == "ok"

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == logged


def test_structured_audit_logger_without_file_only_emits_log(caplog):
    audit_logger = StructuredAuditLogger(log_path=None)

    with caplog.at_level(logging.INFO, logger="project_assistant.audit"):
        audit_logger.record(_sample_record(mode="rag", sql_queries=[]))

    assert len(caplog.records) == 1
    parsed = json.loads(caplog.records[0].message)
    assert parsed["mode"] == "rag"
    assert parsed["sql_queries"] == []


def test_audit_event_logger_is_enabled_at_info_with_json_stdout_handler():
    assert audit_event_logger.isEnabledFor(logging.INFO)
    assert len(audit_event_logger.handlers) >= 1
    formatter = audit_event_logger.handlers[0].formatter
    assert formatter is not None
    assert formatter._fmt == "%(message)s"
