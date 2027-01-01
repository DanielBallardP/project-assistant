"""Scoring of full answers. Pure functions: no LLM, no network, no database."""

import json
import re
from typing import Any

from pydantic import BaseModel

from evals.retrieval_eval import Question
from project_assistant.rag.answering import ABSTAIN_ANSWER

_NUMBER = re.compile(r"\d[\d.,]*\d|\d")


class RunResult(BaseModel):
    answer: str = ""
    cited: list[str] = []
    retrieved: list[str] = []
    abstained: bool = False
    tools: list[str] = []
    db_evidence: list[dict[str, Any]] = []
    error: str | None = None
    completed: bool = False
    seconds: float = 0.0


class Check(BaseModel):
    name: str
    passed: bool
    detail: str = ""


def collect_run(events: list[tuple[str, dict[str, Any]]]) -> RunResult:
    """Fold the SSE events of one request into a single result."""
    run = RunResult()
    tokens: list[str] = []
    for name, data in events:
        if name == "message":
            tokens.append(str(data.get("token", "")))
        elif name == "sources":
            run.retrieved = [source["doc_id"] for source in data.get("sources", [])]
        elif name == "citations":
            run.cited = list(data.get("cited", []))
            run.abstained = bool(data.get("abstained"))
        elif name == "tool" and data.get("status") == "start":
            run.tools.append(str(data.get("name", "")))
        elif name == "db_evidence":
            run.db_evidence = list(data.get("queries", []))
        elif name == "error":
            run.error = str(data.get("error") or data.get("detail") or "error")
        elif name == "done":
            run.completed = True
    run.answer = "".join(tokens).strip()
    return run


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse a complete Server-Sent Events body into (event, data) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    for frame in text.replace("\r\n", "\n").split("\n\n"):
        event = "message"
        data_lines: list[str] = []
        for line in frame.split("\n"):
            if line.startswith("event:"):
                event = line[len("event:") :].strip() or "message"
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())
        if data_lines:
            events.append((event, json.loads("\n".join(data_lines))))
    return events


def normalize(text: str) -> str:
    """Make text comparable: odd spaces, spacing around ° and %, case."""
    for space in ("\u00a0", "\u202f", "\u2009"):
        text = text.replace(space, " ")
    text = re.sub(r"\s*°\s*", "°", text)
    text = re.sub(r"\s+%", "%", text)
    return re.sub(r"\s+", " ", text).casefold().strip()


def number_candidates(token: str) -> set[float]:
    """All plausible values of a number token ('54,5', '26.903,53', '1.727')."""
    candidates: set[float] = set()

    def add(text: str) -> None:
        try:
            candidates.add(float(text))
        except ValueError:
            pass

    has_dot, has_comma = "." in token, "," in token
    if has_dot and has_comma:
        if token.rfind(",") > token.rfind("."):
            add(token.replace(".", "").replace(",", "."))  # German: 26.903,53
        else:
            add(token.replace(",", ""))  # English: 26,903.53
    elif has_comma:
        add(token.replace(",", "."))  # decimal comma: 54,5
        if re.fullmatch(r"\d{1,3}(,\d{3})+", token):
            add(token.replace(",", ""))  # thousands comma: 1,727
    elif has_dot:
        add(token)  # decimal point: 54.5
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", token):
            add(token.replace(".", ""))  # thousands point: 26.903
    else:
        add(token)
    return candidates


def answer_numbers(text: str) -> set[float]:
    return {
        value for token in _NUMBER.findall(text) for value in number_candidates(token)
    }


def _has_number(numbers: set[float], value: float, tolerance: float = 0.006) -> bool:
    return any(abs(candidate - value) <= tolerance for candidate in numbers)


def numeric_cells(rows: list[list[Any]]) -> list[float]:
    """The numbers in a SQL result (text, NULL and booleans are ignored)."""
    return [
        float(cell)
        for row in rows
        for cell in row
        if isinstance(cell, (int, float)) and not isinstance(cell, bool)
    ]


def score_answer(
    q: Question, run: RunResult, sql_numbers: list[float] | None = None
) -> list[Check]:
    checks = [
        Check(
            name="completed",
            passed=run.completed and run.error is None,
            detail=run.error or "",
        )
    ]
    answer = normalize(run.answer)

    for expected in q.expected_contains:
        checks.append(
            Check(name=f"contains {expected!r}", passed=normalize(expected) in answer)
        )
    for forbidden in q.forbidden_contains:
        checks.append(
            Check(
                name=f"lacks {forbidden!r}", passed=normalize(forbidden) not in answer
            )
        )
    for pattern in q.forbidden_patterns:
        match = re.search(pattern, run.answer)
        checks.append(
            Check(
                name=f"no match {pattern!r}",
                passed=match is None,
                detail=match.group(0) if match else "",
            )
        )
    if q.expected_behavior == "abstain":
        checks.append(
            Check(name="abstains", passed=normalize(ABSTAIN_ANSWER) in answer)
        )
    if sql_numbers:
        numbers = answer_numbers(run.answer)
        for value in sql_numbers:
            checks.append(
                Check(name=f"number {value}", passed=_has_number(numbers, value))
            )
    for source in q.expected_sources:
        checks.append(Check(name=f"cites {source}", passed=source in run.cited))
    for source in q.forbidden_sources:
        shown = source in run.retrieved or source in run.cited
        checks.append(Check(name=f"never shows {source}", passed=not shown))
    return checks


def all_passed(checks: list[Check]) -> bool:
    return all(check.passed for check in checks)
