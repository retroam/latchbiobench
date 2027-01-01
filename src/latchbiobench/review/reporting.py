"""Terminal, JSON, and PR-ready Markdown report formatters for LatchBioBench review."""

from __future__ import annotations

import json
from collections.abc import Sequence

from latchbiobench.review.rubric import ReviewReport, TaskLintResult, TaskReviewResult


def format_lint_terminal(results: Sequence[TaskLintResult]) -> str:
    """Format static lint results as a concise terminal report."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    total_errors = sum(r.error_count for r in results)
    total_warnings = sum(r.warning_count for r in results)

    lines: list[str] = [
        (
            f"LatchBioBench Static Lint - {passed}/{total} tasks clean "
            f"({total_errors} error(s), {total_warnings} warning(s))"
        ),
        "-" * 78,
    ]
    for res in results:
        if not res.findings:
            continue
        lines.append(f"[{res.benchmark}] {res.task_id}")
        for f in res.findings:
            tag = "ERR " if f.severity == "error" else "WARN"
            lines.append(f"  {tag} {f.rule_id} ({f.rule_name}): {f.message}")

    if total_errors == 0 and total_warnings == 0:
        lines.append("All checked tasks passed all static rules (LBB001-LBB008).")
    return "\n".join(lines)


def format_review_terminal(report: ReviewReport) -> str:
    """Format an aggregate LLM review report for terminal output."""
    lines: list[str] = [
        "=" * 80,
        f"LatchBioBench Pre-Human LLM Review ({report.rubric_name} v{report.rubric_version})",
        f"Model: {report.model} | Mode: {report.mode} | Tasks: {report.total_tasks}",
        (
            f"Summary: {report.passed_tasks} PASS, {report.failed_tasks} FAIL, "
            f"{report.error_tasks} ERROR"
        ),
        "=" * 80,
        "",
        "Per-Criterion Results:",
        f"  {'Criterion':<36} {'Sev':<8} {'Pass':>4} {'Fail':>4} {'N/A':>4} {'Err':>4} {'Rate':>7}",
        "  " + "-" * 72,
    ]
    for row in report.criterion_stats():
        rate_pct = f"{row['pass_rate'] * 100:5.1f}%"
        lines.append(
            f"  {row['id']:<36} {row['severity']:<8} "
            f"{row['pass']:>4} {row['fail']:>4} {row['not_applicable']:>4} "
            f"{row['error']:>4} {rate_pct:>7}"
        )

    lines.extend(
        [
            "",
            "Per-Benchmark Summary:",
            f"  {'Benchmark':<34} {'Total':>5} {'Pass':>5} {'Fail':>5} {'Err':>5}",
            "  " + "-" * 58,
        ]
    )
    for b in report.benchmark_stats():
        lines.append(
            f"  {b['benchmark']:<34} {b['total']:>5} {b['pass']:>5} {b['fail']:>5} {b['error']:>5}"
        )

    if report.submission_result is not None:
        lines.extend(["", "Package-Level inspect_evals Submission Review:"])
        lines.extend(_format_single_task_terminal(report.submission_result, show_passing=True))

    flagged = [r for r in report.results if r.status != "pass"]
    if flagged:
        lines.extend(["", f"Tasks Requiring Attention ({len(flagged)}):"])
        for res in flagged:
            lines.extend(_format_single_task_terminal(res, show_passing=False))
    else:
        lines.extend(["", "All reviewed tasks passed every applicable rubric criterion."])

    return "\n".join(lines)


def _format_single_task_terminal(res: TaskReviewResult, *, show_passing: bool) -> list[str]:
    lines = [
        (
            f"  [{res.status.upper()}] {res.task_id} "
            f"({res.passed_count}/{res.applicable_count} passed, {res.failed_count} failed, "
            f"{res.error_count} error)"
        )
    ]
    if res.summary:
        lines.append(f"    Summary: {res.summary}")
    for j in res.judgments:
        if not show_passing and j.outcome in ("pass", "not_applicable"):
            continue
        lines.append(
            f"    - [{j.outcome.upper()} | {j.severity}] {j.criterion_id}: {j.explanation}"
        )
    if res.lint_result is not None and res.lint_result.findings:
        for f in res.lint_result.findings:
            lines.append(f"    - [LINT {f.severity.upper()}] {f.rule_id}: {f.message}")
    return lines


def format_review_markdown(report: ReviewReport) -> str:
    """Format an aggregate LLM review report as PR-ready Markdown (like `/review`)."""
    lines: list[str] = [
        "# LatchBioBench Pre-Human LLM Review",
        "",
        f"- **Rubric:** `{report.rubric_name}` (`v{report.rubric_version}`)",
        f"- **Model:** `{report.model}` | **Mode:** `{report.mode}`",
        f"- **Generated:** `{report.created_at}`",
        (
            f"- **Outcome:** **{report.passed_tasks}/{report.total_tasks} PASS**, "
            f"**{report.failed_tasks} FAIL**, **{report.error_tasks} ERROR**"
        ),
        "",
        "## Per-Criterion Pass Rates",
        "",
        "| Criterion | Severity | Pass | Fail | N/A | Error | Pass Rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.criterion_stats():
        lines.append(
            f"| `{row['id']}` | {row['severity']} | {row['pass']} | {row['fail']} | "
            f"{row['not_applicable']} | {row['error']} | {row['pass_rate'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Per-Benchmark Summary",
            "",
            "| Benchmark | Total | Pass | Fail | Error |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in report.benchmark_stats():
        lines.append(
            f"| `{b['benchmark']}` | {b['total']} | {b['pass']} | {b['fail']} | {b['error']} |"
        )

    if report.submission_result is not None:
        sub = report.submission_result
        lines.extend(
            [
                "",
                f"## Inspect Evals Submission Review (`{sub.status.upper()}`)",
                "",
                sub.summary or "",
                "",
                "| Criterion | Severity | Outcome | Explanation |",
                "| --- | --- | --- | --- |",
            ]
        )
        for j in sub.judgments:
            expl = j.explanation.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{j.criterion_id}` | {j.severity} | **{j.outcome}** | {expl} |")

    flagged = [r for r in report.results if r.status != "pass"]
    lines.extend(["", f"## Flagged Tasks ({len(flagged)})", ""])
    if not flagged:
        lines.append("No tasks failed any applicable rubric criteria.")
    else:
        for res in flagged:
            lines.extend(
                [
                    (
                        f"<details><summary><strong>[{res.status.upper()}]</strong> "
                        f"<code>{res.task_id}</code> "
                        f"({res.passed_count}/{res.applicable_count} passed, "
                        f"{res.failed_count} failed)</summary>"
                    ),
                    "",
                ]
            )
            if res.summary:
                lines.append(f"**Summary:** {res.summary}")
                lines.append("")
            lines.append("| Criterion | Severity | Outcome | Explanation |")
            lines.append("| --- | --- | --- | --- |")
            for j in res.judgments:
                expl = j.explanation.replace("|", "\\|").replace("\n", " ")
                lines.append(f"| `{j.criterion_id}` | {j.severity} | `{j.outcome}` | {expl} |")
            lines.extend(["", "</details>", ""])

    return "\n".join(lines).rstrip() + "\n"


def format_review_json(report: ReviewReport) -> str:
    """Serialize a ``ReviewReport`` as pretty-printed JSON."""
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
