from evals.rescore import rescore
from evals.retrieval_eval import Question


def make_record(**kwargs) -> dict:
    return {
        "question_id": "q02",
        "category": "sql",
        "mode": "agent",
        "run": 1,
        "passed": False,
        "failed_checks": ["contains 'OP-007'"],
        "answer": "Freigabe der Berechnung Kühlwasserring",
        "cited": [],
        "retrieved": [],
        "tools": ["query_database"],
        "error": None,
        "seconds": 5.0,
        **kwargs,
    }


def make_question(**kwargs) -> Question:
    return Question(**{"id": "q02", "category": "sql", "question": "?", **kwargs})


def test_rescore_applies_new_expectations_to_saved_answers():
    questions = {"q02": make_question(expected_contains=["Kühlwasserring"])}

    result = rescore([make_record()], questions, {})

    assert result[0]["passed"] is True
    assert result[0]["failed_checks"] == []


def test_rescore_keeps_incomplete_runs_failed():
    record = make_record(failed_checks=["completed"], error="boom", answer="")

    result = rescore([record], {"q02": make_question()}, {})

    assert result[0]["passed"] is False
    assert result[0]["failed_checks"] == ["completed"]


def test_rescore_drops_records_of_removed_questions():
    result = rescore([make_record(question_id="q99")], {"q02": make_question()}, {})

    assert result == []
