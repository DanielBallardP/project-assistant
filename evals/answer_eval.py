"""Usage (from the project root, with the app running on --base-url):

    uv run python -m evals.answer_eval --only q01 --runs 1 --modes agent   # dry run
    uv run python -m evals.answer_eval                                     # everything

Results are appended to evals/results/answers.jsonl. Finished runs are skipped,
so an interrupted evaluation can simply be started again.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from evals.answer_scoring import (
    RunResult,
    all_passed,
    collect_run,
    numeric_cells,
    parse_sse,
    score_answer,
)
from evals.retrieval_eval import Question, load_questions
from project_assistant.sql_tool import SqlToolError, run_query

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "project.db"
DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "answers.jsonl"
ENDPOINTS = {"agent": "/agent/stream", "rag": "/chat/stream"}


def expected_sql_numbers(questions: list[Question]) -> dict[str, list[float]]:
    """The numbers the database says the answer must contain."""
    numbers: dict[str, list[float]] = {}
    for q in questions:
        if q.expected_sql:
            try:
                result = run_query(
                    q.expected_sql, db_path=DB_PATH, role="projektleitung"
                )
            except SqlToolError as exc:
                raise SystemExit(f"{q.id}: expected_sql failed: {exc}") from exc
            numbers[q.id] = numeric_cells(result.rows)
    return numbers


def finished_keys(path: Path) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    if not path.exists():
        return keys
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                keys.add((record["question_id"], record["mode"], record["run"]))
    return keys


async def ask(
    client: httpx.AsyncClient,
    mode: str,
    q: Question,
    auth_headers: dict[str, str],
) -> RunResult:
    started = time.monotonic()
    try:
        response = await client.post(
            ENDPOINTS[mode],
            json={"message": q.question},
            headers=auth_headers,
        )
        response.raise_for_status()
        run = collect_run(parse_sse(response.content.decode("utf-8")))
    except (httpx.HTTPError, ValueError) as exc:  # a failed run is data, not a crash
        run = RunResult(error=f"{type(exc).__name__}: {exc}")
    run.seconds = round(time.monotonic() - started, 1)
    return run


async def fetch_mock_tokens(mock_oidc_url: str, roles: set[str]) -> dict[str, str]:
    url = f"{mock_oidc_url.rstrip('/')}/token"
    tokens: dict[str, str] = {}
    async with httpx.AsyncClient(timeout=10.0) as client:
        for role in sorted(roles):
            response = await client.post(url, json={"persona": role})
            response.raise_for_status()
            tokens[role] = response.json()["access_token"]
    return tokens


async def main(args: argparse.Namespace) -> None:
    all_questions = load_questions()
    if args.only:
        missing = set(args.only) - {q.id for q in all_questions}
        if missing:
            raise SystemExit(f"Unknown question ids: {sorted(missing)}")
    questions = [q for q in all_questions if not args.only or q.id in args.only]
    sql_numbers = expected_sql_numbers(questions)

    tokens: dict[str, str] = {}
    if args.mock_oidc_url:
        tokens = await fetch_mock_tokens(
            args.mock_oidc_url, {q.user_role for q in questions}
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = finished_keys(args.out)
    executed = skipped = 0

    async with httpx.AsyncClient(
        base_url=args.base_url, timeout=httpx.Timeout(args.timeout)
    ) as client:
        for q in questions:
            for mode in args.modes:
                for run_number in range(1, args.runs + 1):
                    if (q.id, mode, run_number) in done:
                        skipped += 1
                        continue
                    headers = (
                        {"Authorization": f"Bearer {tokens[q.user_role]}"}
                        if args.mock_oidc_url
                        else {"X-Demo-Role": q.user_role}
                    )
                    run = await ask(client, mode, q, headers)
                    checks = score_answer(q, run, sql_numbers.get(q.id))
                    failed = [check.name for check in checks if not check.passed]
                    record = {
                        "question_id": q.id,
                        "category": q.category,
                        "mode": mode,
                        "run": run_number,
                        "role": q.user_role,
                        "passed": all_passed(checks),
                        "failed_checks": failed,
                        "answer": run.answer,
                        "cited": run.cited,
                        "retrieved": run.retrieved,
                        "tools": run.tools,
                        "error": run.error,
                        "seconds": run.seconds,
                    }
                    with args.out.open("a", encoding="utf-8") as file:
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    executed += 1
                    status = "PASS" if record["passed"] else "FAIL"
                    detail = "" if record["passed"] else "  " + ", ".join(failed)
                    print(
                        f"{q.id} {mode:<5} run {run_number}: {status} "
                        f"({run.seconds:.0f}s){detail}",
                        flush=True,
                    )

    print(f"\n{executed} runs executed, {skipped} skipped (already in {args.out.name})")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--modes", nargs="+", choices=sorted(ENDPOINTS), default=["agent", "rag"]
    )
    parser.add_argument("--only", nargs="+", metavar="ID")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument(
        "--mock-oidc-url",
        help="Fetch RS256 Bearer tokens from scripts/mock_oidc.py instead of sending X-Demo-Role",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
