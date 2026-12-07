"""Usage: uv run python -m evals.report [--file PATH] [--markdown evals/RESULTS.md]"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parent / "results" / "answers.jsonl"


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def pass_rates(records: list[dict], key: str) -> dict[tuple[str, str], tuple[int, int]]:
    """Map (value of key, mode) to (passed runs, total runs)."""
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        cell = counts[(record[key], record["mode"])]
        cell[0] += record["passed"]
        cell[1] += 1
    return {group: (cell[0], cell[1]) for group, cell in counts.items()}


def _rate(passed: int, total: int) -> str:
    return f"{passed}/{total} ({passed / total:.0%})" if total else "-"


def _cell(passed: int, total: int) -> str:
    unstable = " ~" if 0 < passed < total else ""
    return f"{passed}/{total}{unstable}"


def build_report(records: list[dict]) -> str:
    if not records:
        return "No results."
    modes = sorted({record["mode"] for record in records})
    header = "| {} | " + " | ".join(modes) + " |"
    divider = "|---|" + "---|" * len(modes)
    out: list[str] = []

    out += ["## Overall", "", "| Mode | Passed | Median seconds |", "|---|---|---|"]
    for mode in modes:
        rows = [r for r in records if r["mode"] == mode]
        passed = sum(r["passed"] for r in rows)
        median = statistics.median([r["seconds"] for r in rows])
        out.append(f"| {mode} | {_rate(passed, len(rows))} | {median:.0f} |")

    out += ["", "## By category", "", header.format("Category"), divider]
    by_category = pass_rates(records, "category")
    for category in sorted({record["category"] for record in records}):
        cells = [
            _rate(*by_category[(category, mode)])
            if (category, mode) in by_category
            else "-"
            for mode in modes
        ]
        out.append(f"| {category} | " + " | ".join(cells) + " |")

    out += ["", "## By question", "", header.format("Question"), divider]
    by_question = pass_rates(records, "question_id")
    for question_id in sorted({record["question_id"] for record in records}):
        cells = [
            _cell(*by_question[(question_id, mode)])
            if (question_id, mode) in by_question
            else "-"
            for mode in modes
        ]
        out.append(f"| {question_id} | " + " | ".join(cells) + " |")
    out += ["", "~ = unstable: passed in some runs and failed in others."]

    failures: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for record in records:
        for check in record["failed_checks"]:
            failures[(record["question_id"], record["mode"])][check] += 1
    out += ["", "## Failed checks", ""]
    if not failures:
        out.append("None.")
    for (question_id, mode), checks in sorted(failures.items()):
        detail = ", ".join(f"{name} x{count}" for name, count in sorted(checks.items()))
        out.append(f"- {question_id} {mode}: {detail}")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument(
        "--markdown", type=Path, help="also write the report to this file"
    )
    args = parser.parse_args()

    report = build_report(load_records(args.file))
    print(report)
    if args.markdown:
        args.markdown.write_text(report + "\n", encoding="utf-8")
