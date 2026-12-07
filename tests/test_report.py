from evals.report import build_report, pass_rates


def record(question_id, mode, passed, category="doc", seconds=10.0, failed=None):
    return {
        "question_id": question_id,
        "category": category,
        "mode": mode,
        "run": 1,
        "passed": passed,
        "failed_checks": failed or [],
        "seconds": seconds,
    }


def test_pass_rates_group_by_key_and_mode():
    records = [
        record("q01", "agent", True),
        record("q01", "agent", False),
        record("q01", "rag", False),
    ]

    assert pass_rates(records, "question_id") == {
        ("q01", "agent"): (1, 2),
        ("q01", "rag"): (0, 1),
    }


def test_report_marks_unstable_questions():
    records = [
        record("q01", "agent", True),
        record("q01", "agent", False, failed=["x"]),
    ]

    assert "1/2 ~" in build_report(records)


def test_report_lists_failed_checks_with_counts():
    failed = ["contains 'Peter Gruber'"]
    records = [
        record("q03", "agent", False, failed=failed),
        record("q03", "agent", False, failed=failed),
    ]

    assert "q03 agent: contains 'Peter Gruber' x2" in build_report(records)


def test_report_handles_no_records():
    assert build_report([]) == "No results."
