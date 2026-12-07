"""Usage: uv run python -m evals.rescore [--file PATH] [--out PATH]

Applies the CURRENT questions.yaml to the saved answers without asking the model
again. The raw file stays untouched; the new verdicts go to a second file.
"""

import argparse
import json
from pathlib import Path

from evals.answer_eval import DEFAULT_OUT, expected_sql_numbers
from evals.answer_scoring import RunResult, all_passed, score_answer
from evals.report import build_report, load_records
from evals.retrieval_eval import Question, load_questions


def rescore(
    records: list[dict],
    questions: dict[str, Question],
    sql_numbers: dict[str, list[float]],
) -> list[dict]:
    updated: list[dict] = []
    for record in records:
        q = questions.get(record["question_id"])
        if q is None:  # the question was removed from the YAML
            continue
        run = RunResult(
            answer=record["answer"],
            cited=record["cited"],
            retrieved=record["retrieved"],
            tools=record["tools"],
            error=record["error"],
            completed="completed" not in record["failed_checks"],
            seconds=record["seconds"],
        )
        checks = score_answer(q, run, sql_numbers.get(q.id))
        updated.append(
            {
                **record,
                "category": q.category,
                "passed": all_passed(checks),
                "failed_checks": [check.name for check in checks if not check.passed],
            }
        )
    return updated


def verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--file", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT.with_name("answers_rescored.jsonl")
    )
    args = parser.parse_args()

    records = load_records(args.file)
    questions = {q.id: q for q in load_questions()}
    updated = rescore(
        records, questions, expected_sql_numbers(list(questions.values()))
    )
    args.out.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in updated),
        encoding="utf-8",
    )

    before = {
        (r["question_id"], r["mode"], r["run"]): r["passed"] for r in records
    }
    print("Changed verdicts:")
    changed = 0
    for record in updated:
        key = (record["question_id"], record["mode"], record["run"])
        if before[key] != record["passed"]:
            changed += 1
            print(
                f"  {key[0]} {key[1]} run {key[2]}: "
                f"{verdict(before[key])} -> {verdict(record['passed'])}"
            )
    if not changed:
        print("  none")
    print()
    print(build_report(updated))


if __name__ == "__main__":
    main()