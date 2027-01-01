import pytest

from evals.answer_scoring import (
    RunResult,
    answer_numbers,
    collect_run,
    normalize,
    numeric_cells,
    parse_sse,
    score_answer,
)
from evals.retrieval_eval import Question
from project_assistant.rag.answering import ABSTAIN_ANSWER


def make_question(**kwargs) -> Question:
    return Question(**{"id": "t", "category": "doc", "question": "?", **kwargs})


def make_run(answer: str = "", **kwargs) -> RunResult:
    return RunResult(answer=answer, completed=True, **kwargs)


def failed(checks) -> list[str]:
    return [check.name for check in checks if not check.passed]


def test_collect_run_builds_result_from_events():
    events = [
        ("tool", {"name": "search_documents", "status": "start"}),
        ("tool", {"name": "search_documents", "status": "done"}),
        ("sources", {"sources": [{"doc_id": "A"}, {"doc_id": "B"}]}),
        ("message", {"token": "Antwort "}),
        ("message", {"token": "[A]"}),
        ("citations", {"cited": ["A"], "abstained": False}),
        (
            "db_evidence",
            {"queries": [{"sql": "SELECT 1", "columns": ["1"], "rows": [[1]]}]},
        ),
        ("done", {}),
    ]

    run = collect_run(events)

    assert run.answer == "Antwort [A]"
    assert run.tools == ["search_documents"]
    assert run.retrieved == ["A", "B"]
    assert run.cited == ["A"]
    assert len(run.db_evidence) == 1
    assert run.db_evidence[0]["sql"] == "SELECT 1"
    assert run.completed and run.error is None


def test_collect_run_records_errors_and_missing_done():
    run = collect_run([("error", {"error": "boom"})])

    assert run.error == "boom"
    assert not run.completed


def test_normalize_unifies_spacing_and_case():
    assert normalize("150\u202f°C") == normalize("150 °C")
    assert normalize("71 %") == "71%"
    assert normalize("Peter   Gruber") == "peter gruber"


def test_expected_text_is_found_despite_odd_spaces():
    q = make_question(expected_contains=["150 °C"])

    assert failed(score_answer(q, make_run("Maximal 150\u00a0°C."))) == []


def test_missing_expected_text_fails():
    q = make_question(expected_contains=["Peter Gruber"])

    result = failed(score_answer(q, make_run("Die Schweißaufsicht.")))

    assert result == ["contains 'Peter Gruber'"]


def test_forbidden_text_fails():
    q = make_question(forbidden_contains=["200 °C"])

    assert failed(score_answer(q, make_run("Früher 200 °C."))) == ["lacks '200 °C'"]
    assert failed(score_answer(q, make_run("Maximal 150 °C."))) == []


@pytest.mark.parametrize(
    ("answer", "ok"),
    [("Fällig am 03.12.2026.", False), ("Es ist kein Datum hinterlegt.", True)],
)
def test_forbidden_pattern_blocks_invented_dates(answer, ok):
    q = make_question(forbidden_patterns=[r"\d{2}\.\d{2}\.\d{4}"])

    assert (failed(score_answer(q, make_run(answer))) == []) is ok


@pytest.mark.parametrize(
    ("answer", "ok"), [(ABSTAIN_ANSWER, True), ("Es sind 24 bar.", False)]
)
def test_abstain_behavior(answer, ok):
    q = make_question(expected_behavior="abstain")

    assert (failed(score_answer(q, make_run(answer))) == []) is ok


def test_expected_sources_must_be_cited_not_just_retrieved():
    q = make_question(expected_sources=["A", "B"])
    run = make_run("x", cited=["A"], retrieved=["A", "B"])

    assert failed(score_answer(q, run)) == ["cites B"]


def test_forbidden_source_must_not_appear_at_all():
    q = make_question(forbidden_sources=["LB-2026"])

    leaked = failed(score_answer(q, make_run("x", retrieved=["LB-2026"])))

    assert leaked == ["never shows LB-2026"]
    assert failed(score_answer(q, make_run("x", retrieved=["QH-001"]))) == []


@pytest.mark.parametrize(
    ("text", "value", "ok"),
    [
        ("Peter Gruber hat 54,5 Stunden gebucht.", 54.5, True),
        ("Insgesamt 54.5 hours.", 54.5, True),
        ("1.727,5 Stunden", 1727.5, True),
        ("26.903,53 Euro", 26903.53, True),
        ("26.903 Euro", 26903.0, True),
        ("3669 Stunden", 611.5, False),
    ],
)
def test_sql_numbers_are_found_in_german_and_english_formats(text, value, ok):
    q = make_question()

    assert (failed(score_answer(q, make_run(text), sql_numbers=[value])) == []) is ok


def test_incomplete_run_fails_the_completed_check():
    run = RunResult(answer="Antwort")

    assert failed(score_answer(make_question(), run)) == ["completed"]


def test_dates_do_not_break_number_extraction():
    assert 2026.0 in answer_numbers("Am 30.11.2026 und 2026-11-30")


def test_numeric_cells_ignores_text_null_and_booleans():
    assert numeric_cells([["OP-001", 3, None, 2.5, True]]) == [3.0, 2.5]


def test_parse_sse_reads_events_and_default_message_event():
    body = (
        'event: tool\ndata: {"name": "search_documents", "status": "start"}\n\n'
        'data: {"token": "Prüfdruck 24 bar"}\n\n'
        "event: done\ndata: {}\n\n"
    )

    assert parse_sse(body) == [
        ("tool", {"name": "search_documents", "status": "start"}),
        ("message", {"token": "Prüfdruck 24 bar"}),
        ("done", {}),
    ]


def test_parse_sse_ignores_empty_frames_and_handles_crlf():
    assert parse_sse("event: done\r\ndata: {}\r\n\r\n\r\n") == [("done", {})]


def test_a_recorded_agent_stream_scores_as_passed():
    body = (
        'event: tool\ndata: {"name": "search_documents", "status": "start"}\n\n'
        'event: tool\ndata: {"name": "search_documents", "status": "done"}\n\n'
        'event: sources\ndata: {"sources": [{"doc_id": "PP-2041-A"}, {"doc_id": "QH-001"}]}\n\n'
        'data: {"token": "Der Prüfdruck für Strang A betrug 24 bar [PP-2041-A]."}\n\n'
        'event: citations\ndata: {"cited": ["PP-2041-A"], "abstained": false}\n\n'
        "event: done\ndata: {}\n\n"
    )
    q = make_question(
        expected_contains=["24 bar"],
        expected_sources=["PP-2041-A"],
        forbidden_sources=["LB-2026"],
    )

    run = collect_run(parse_sse(body))

    assert failed(score_answer(q, run)) == []
    assert run.tools == ["search_documents"]
