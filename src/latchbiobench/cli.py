"""CLI for LatchBioBench pre-human LLM review (`check`), static linting (`lint`), and task listing."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

from latchbiobench.data_manifest import PACKAGE_DIR
from latchbiobench.review import (
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_REVIEW_RETRIES,
    DEFAULT_SUBMISSION_RUBRIC_PATH,
    DEFAULT_TASK_RUBRIC_PATH,
    JudgeMode,
    TaskReviewResult,
    build_task_dossier,
    discover_task_records,
    format_lint_terminal,
    format_review_json,
    format_review_markdown,
    format_review_terminal,
    lint_tasks_async,
    load_rubric,
    review_tasks,
)

FailOnCheck = Literal["critical", "major", "any", "none"]
FailOnLint = Literal["error", "warning", "none"]


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from a local ``.env`` file without overriding existing env vars."""
    candidates: list[Path] = [Path.cwd() / ".env"]
    repo_env = PACKAGE_DIR.parent.parent / ".env"
    if repo_env not in candidates:
        candidates.append(repo_env)

    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, raw_val = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            val = raw_val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].rstrip()
            os.environ.setdefault(key, val)
        break


def _add_task_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "targets",
        nargs="*",
        help=(
            "Optional task IDs, substring/glob patterns, benchmark names, or paths to task "
            ".json files / directories. Omit to target all matching tasks."
        ),
    )
    parser.add_argument(
        "-b",
        "--benchmark",
        dest="benchmarks",
        action="append",
        default=None,
        help="Filter by sub-benchmark name (repeatable or comma-separated).",
    )
    parser.add_argument(
        "-t",
        "--tier",
        dest="tiers",
        action="append",
        default=None,
        help="Filter by tier (tier1_json, tier2_deterministic, tier2_rubric, tier2_multistep).",
    )
    parser.add_argument(
        "--no-rubric",
        action="store_true",
        help="Exclude LLM-rubric tasks.",
    )
    parser.add_argument(
        "--no-multistep",
        action="store_true",
        help="Exclude multistep tasks.",
    )
    parser.add_argument(
        "--no-large-files",
        action="store_true",
        help="Exclude the split-file task stibacterialbench__eval-240730.",
    )
    parser.add_argument(
        "--max-data-size-mb",
        type=float,
        default=None,
        help="Exclude tasks with known/estimated data size exceeding this cap (MB).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of matched tasks to process.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``latchbiobench`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="latchbiobench",
        description=(
            "Pre-human LLM quality review (`check`), static linting (`lint`), and discovery "
            "CLI for LatchBioBench Inspect AI tasks (modeled on Harbor's `harbor check`)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # `latchbiobench check`
    check_p = subparsers.add_parser(
        "check",
        help="Run LLM-as-a-judge pre-human rubric review across LatchBioBench tasks.",
        description=(
            "Grade selected LatchBioBench tasks against a TOML quality rubric using an "
            "Inspect AI model (for example `anthropic/claude-sonnet-4-5` or "
            "`openai/gpt-5-nano`) before human review."
        ),
    )
    _add_task_filter_args(check_p)
    check_p.add_argument(
        "-m",
        "--model",
        default=None,
        help=(
            "Inspect AI reviewer model ('<provider/model>', e.g. 'anthropic/claude-sonnet-4-5' "
            "or 'openai/gpt-5-nano'). Falls back to LATCHBIOBENCH_REVIEW_MODEL or "
            "INSPECT_EVAL_MODEL."
        ),
    )
    check_p.add_argument(
        "-r",
        "--rubric",
        type=Path,
        default=None,
        help=(f"Path to a custom TOML review rubric (default: {DEFAULT_TASK_RUBRIC_PATH.name})."),
    )
    check_p.add_argument(
        "--mode",
        choices=("batch", "individual"),
        default=None,
        help="Judge call mode: 'batch' (1 call/task) or 'individual' (1 call/criterion).",
    )
    check_p.add_argument(
        "--criteria",
        default=None,
        help="Comma-separated subset of rubric criterion IDs to evaluate.",
    )
    check_p.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENCY,
        help=f"Maximum concurrent LLM calls (default: {DEFAULT_MAX_CONCURRENCY}).",
    )
    check_p.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_REVIEW_RETRIES,
        help=f"Retries on malformed JSON judge responses (default: {DEFAULT_REVIEW_RETRIES}).",
    )
    check_p.add_argument(
        "--no-lint",
        action="store_true",
        help="Skip running deterministic static lint checks alongside LLM review.",
    )
    check_p.add_argument(
        "--submission",
        action="store_true",
        help="Also run the package-level inspect_evals submission readiness rubric.",
    )
    check_p.add_argument(
        "--submission-rubric",
        type=Path,
        default=None,
        help=(
            "Path to a custom package-level submission rubric TOML "
            f"(default: {DEFAULT_SUBMISSION_RUBRIC_PATH.name})."
        ),
    )
    check_p.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run static lint, build task dossiers, and print the review plan without "
            "calling an LLM."
        ),
    )
    check_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write the full structured JSON review report to this path.",
    )
    check_p.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Write a PR-ready Markdown review summary to this path.",
    )
    check_p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON report to stdout instead of the terminal table.",
    )
    check_p.add_argument(
        "--fail-on",
        choices=("critical", "major", "any", "none"),
        default="critical",
        help="Exit with code 1 if any task fails at or above this severity (default: critical).",
    )
    check_p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress per-task progress lines on stderr.",
    )

    # `latchbiobench lint`
    lint_p = subparsers.add_parser(
        "lint",
        help="Run deterministic static quality checks (LBB001-LBB008) without calling an LLM.",
    )
    _add_task_filter_args(lint_p)
    lint_p.add_argument(
        "--json",
        action="store_true",
        help="Print JSON lint output to stdout.",
    )
    lint_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write JSON lint report to this path.",
    )
    lint_p.add_argument(
        "--fail-on",
        choices=("error", "warning", "none"),
        default="error",
        help="Exit with code 1 when findings reach this severity (default: error).",
    )

    # `latchbiobench list`
    list_p = subparsers.add_parser(
        "list",
        help="List matching LatchBioBench task IDs, benchmarks, and tiers.",
    )
    _add_task_filter_args(list_p)
    list_p.add_argument(
        "--json",
        action="store_true",
        help="Output task list as JSON.",
    )

    return parser


def _records_from_args(args: argparse.Namespace) -> list[dict[str, object]]:
    return discover_task_records(
        targets=args.targets or None,
        benchmarks=args.benchmarks,
        tiers=args.tiers,
        include_rubric=not args.no_rubric,
        include_multistep=not args.no_multistep,
        include_large_files=not args.no_large_files,
        max_data_size_mb=args.max_data_size_mb,
        limit=args.limit,
    )


def _cmd_list(args: argparse.Namespace) -> int:
    records = _records_from_args(args)
    if args.json:
        payload = [
            {
                "id": r.get("id"),
                "benchmark": r.get("benchmark"),
                "tier": r.get("tier"),
                "uses_rubric": bool(r.get("uses_rubric")),
                "is_multistep": bool(r.get("is_multistep")),
                "grader_types": r.get("grader_types", []),
            }
            for r in records
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"{'Task ID':<66} {'Tier':<20} {'Flags'}")
    print("-" * 100)
    for r in records:
        flags: list[str] = []
        if r.get("uses_rubric"):
            flags.append("rubric")
        if r.get("is_multistep"):
            flags.append("multistep")
        flag_str = ",".join(flags) if flags else "det"
        print(f"{r.get('id')!s:<66} {r.get('tier')!s:<20} {flag_str}")
    print(f"\nTotal: {len(records)} task(s)")
    return 0


async def _cmd_lint_async(args: argparse.Namespace) -> int:
    records = _records_from_args(args)
    results = await lint_tasks_async(records)
    payload = {
        "total_tasks": len(results),
        "passed_tasks": sum(1 for r in results if r.passed),
        "error_count": sum(r.error_count for r in results),
        "warning_count": sum(r.warning_count for r in results),
        "tasks": [r.to_dict() for r in results],
    }
    json_str = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json_str, encoding="utf-8")

    if args.json:
        print(json_str, end="")
    else:
        print(format_lint_terminal(results))

    fail_on = cast(FailOnLint, args.fail_on)
    if fail_on == "error" and payload["error_count"] > 0:
        return 1
    if fail_on == "warning" and (payload["error_count"] > 0 or payload["warning_count"] > 0):
        return 1
    return 0


async def _cmd_check_async(args: argparse.Namespace) -> int:
    records = _records_from_args(args)
    rubric = load_rubric(args.rubric)
    if args.criteria:
        rubric = rubric.select_criteria([c.strip() for c in args.criteria.split(",") if c.strip()])
    mode = cast(JudgeMode | None, args.mode)

    if args.dry_run:
        lint_results = [] if args.no_lint else await lint_tasks_async(records)
        lint_by_id = {r.task_id: r for r in lint_results}
        effective_mode = mode or rubric.default_mode
        total_calls = 0
        print(
            f"Dry run — rubric={rubric.name} v{rubric.version} | mode={effective_mode} | "
            f"tasks={len(records)} | criteria={len(rubric.criteria)}"
        )
        print("-" * 80)
        for rec in records:
            tid = str(rec.get("id"))
            applicable = [c for c in rubric.criteria if c.is_applicable(rec)]
            dossier = build_task_dossier(rec, lint_result=lint_by_id.get(tid))
            calls = 1 if effective_mode == "batch" else len(applicable)
            total_calls += calls
            lint_res = lint_by_id.get(tid)
            lint_note = (
                f"lint={lint_res.error_count}E/{lint_res.warning_count}W"
                if lint_res is not None
                else "lint=skipped"
            )
            print(
                f"  {tid:<62} {len(applicable):>2} crit | "
                f"{len(dossier):>6} chars | {calls:>2} call(s) | {lint_note}"
            )
        if args.submission:
            sub_rubric = load_rubric(args.submission_rubric or DEFAULT_SUBMISSION_RUBRIC_PATH)
            sub_calls = 1 if effective_mode == "batch" else len(sub_rubric.criteria)
            total_calls += sub_calls
            print(
                f"  {'latchbiobench::inspect_eval_submission':<62} {len(sub_rubric.criteria):>2} crit | "
                f"{sub_calls:>2} call(s)"
            )
        print("-" * 80)
        print(f"Estimated LLM calls: {total_calls}")
        if lint_results:
            print()
            print(format_lint_terminal(lint_results))
        return 0

    model_str = (
        args.model
        or os.environ.get("LATCHBIOBENCH_REVIEW_MODEL")
        or os.environ.get("INSPECT_EVAL_MODEL")
    )
    if not model_str:
        print(
            "Error: no reviewer model configured. Pass `--model <provider/model>` "
            "(for example `--model anthropic/claude-sonnet-4-5` or `--model openai/gpt-5-nano`), "
            "or set `LATCHBIOBENCH_REVIEW_MODEL` / `INSPECT_EVAL_MODEL`.",
            file=sys.stderr,
        )
        return 2

    sub_rubric = (
        load_rubric(args.submission_rubric or DEFAULT_SUBMISSION_RUBRIC_PATH)
        if args.submission
        else None
    )

    def _on_progress(done: int, total: int, res: TaskReviewResult) -> None:
        if args.quiet:
            return
        print(
            f"[{done:>2}/{total}] {res.status.upper():<5} {res.task_id} "
            f"({res.passed_count}/{res.applicable_count} passed, {res.failed_count} failed)",
            file=sys.stderr,
        )

    report = await review_tasks(
        records,
        model=model_str,
        rubric=rubric,
        mode=mode,
        include_lint=not args.no_lint,
        include_submission=bool(args.submission),
        submission_rubric=sub_rubric,
        max_concurrency=args.max_concurrency,
        max_retries=args.retries,
        on_task_complete=_on_progress,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(format_review_json(report), encoding="utf-8")

    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(format_review_markdown(report), encoding="utf-8")

    if args.json:
        print(format_review_json(report), end="")
    else:
        print(format_review_terminal(report))

    fail_on = cast(FailOnCheck, args.fail_on)
    return 1 if report.fails_gate(fail_on) else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``latchbiobench`` CLI."""
    _load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "list":
            return _cmd_list(args)
        if args.command == "lint":
            return asyncio.run(_cmd_lint_async(args))
        if args.command == "check":
            return asyncio.run(_cmd_check_async(args))
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
