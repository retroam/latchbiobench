"""Async LLM-as-a-judge task & submission reviewer (ported from Harbor `harbor check`)."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, Model, get_model

from latchbiobench.data_manifest import TASKS_DIR, load_manifest
from latchbiobench.dataset import (
    LARGE_SPLIT_TASK_IDS,
    LatchBioBenchmark,
    LatchBioTier,
    estimate_task_data_bytes,
    load_task_record,
)
from latchbiobench.review.dossier import build_submission_dossier, build_task_dossier
from latchbiobench.review.lint import lint_task_record_async
from latchbiobench.review.rubric import (
    DEFAULT_SUBMISSION_RUBRIC_PATH,
    DEFAULT_TASK_RUBRIC_PATH,
    VALID_JUDGE_OUTCOMES,
    CriterionJudgment,
    JudgeMode,
    ReviewCriterion,
    ReviewOutcome,
    ReviewReport,
    ReviewRubric,
    TaskLintResult,
    TaskReviewResult,
    load_rubric,
)

DEFAULT_REVIEW_RETRIES = 2
DEFAULT_MAX_CONCURRENCY = 6

REVIEW_SYSTEM_PROMPT = """You are a rigorous benchmark quality reviewer conducting a pre-human LLM audit
for an Inspect AI (`inspect_evals`-style) scientific agent benchmark, modeled on Terminal-Bench / Harbor's
`harbor check` review workflow.

Carefully inspect the provided task dossier (metadata, rendered Inspect prompt, data provisioning,
multistep instructions if any, grader specification, reference answer, author notes, and static lint
findings) and evaluate each requested rubric criterion strictly on the concrete evidence present.

Rules:
1. Be strict, specific, and evidence-based: cite exact field names, prompt phrases, thresholds,
   file paths, or grader rules in your explanations.
2. Use `outcome`:
   - `"pass"`: The dossier clearly satisfies the criterion with no material defect.
   - `"fail"`: There is a concrete defect, mismatch, ambiguity, leakage risk, or validity issue.
   - `"not_applicable"`: The criterion genuinely does not apply to this task.
3. Do NOT guess hidden facts outside the dossier. If something required by a grader is absent from
   the prompt, mark `behavior_in_task_description` as `"fail"`.
4. Return ONLY a single valid JSON object matching the exact schema requested — no prose outside JSON.
"""

_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n(?P<body>.*)\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class ReviewJudgeError(RuntimeError):
    """Raised when an LLM reviewer persistently fails to return valid structured JSON."""

    def __init__(self, message: str, *, attempts: int, last_response: str) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_response = last_response


def resolve_review_model(model: Model | str) -> Model:
    """Resolve a reviewer model string or Inspect ``Model`` instance explicitly."""
    if isinstance(model, Model):
        return model
    cleaned = model.strip()
    if not cleaned:
        raise ValueError(
            "Review model must be a non-empty '<provider/model>' string "
            "(for example 'anthropic/claude-sonnet-4-5' or 'openai/gpt-5-nano')."
        )
    return get_model(  # inspect-evals-lint: ignore[get_model_location] -- offline CLI review tool, not a @task
        cleaned
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    stripped = raw_text.strip()
    if not stripped:
        return None
    fence_match = _JSON_FENCE_RE.match(stripped)
    candidate = fence_match.group("body").strip() if fence_match else stripped
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _parse_outcome(raw_value: Any) -> ReviewOutcome | None:
    if not isinstance(raw_value, str):
        return None
    norm = raw_value.strip().lower()
    if norm not in VALID_JUDGE_OUTCOMES:
        return None
    if norm == "pass":
        return "pass"
    if norm == "fail":
        return "fail"
    return "not_applicable"


def _parse_batch_response(
    raw_text: str,
    criteria: Sequence[ReviewCriterion],
    attempts: int,
) -> tuple[list[CriterionJudgment], str] | None:
    payload = _extract_json_object(raw_text)
    if payload is None:
        return None
    raw_items = payload.get("criteria")
    if not isinstance(raw_items, list):
        return None

    by_id: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            return None
        cid = item.get("id")
        if isinstance(cid, str) and cid.strip():
            by_id[cid.strip()] = item

    judgments: list[CriterionJudgment] = []
    for crit in criteria:
        entry = by_id.get(crit.id)
        if entry is None:
            return None
        outcome = _parse_outcome(entry.get("outcome"))
        explanation = str(entry.get("explanation") or "").strip()
        if outcome is None or not explanation:
            return None
        judgments.append(
            CriterionJudgment(
                criterion_id=crit.id,
                title=crit.title,
                severity=crit.severity,
                outcome=outcome,
                explanation=explanation,
                attempts=attempts,
            )
        )
    summary = str(payload.get("summary") or "").strip()
    return judgments, summary


def _parse_individual_response(
    raw_text: str,
    criterion: ReviewCriterion,
    attempts: int,
) -> CriterionJudgment | None:
    payload = _extract_json_object(raw_text)
    if payload is None:
        return None
    raw_id = payload.get("id")
    if raw_id is not None and str(raw_id).strip() != criterion.id:
        return None
    outcome = _parse_outcome(payload.get("outcome"))
    explanation = str(payload.get("explanation") or "").strip()
    if outcome is None or not explanation:
        return None
    return CriterionJudgment(
        criterion_id=criterion.id,
        title=criterion.title,
        severity=criterion.severity,
        outcome=outcome,
        explanation=explanation,
        attempts=attempts,
    )


def _format_batch_prompt(dossier: str, criteria: Sequence[ReviewCriterion]) -> str:
    crit_blocks: list[str] = []
    for idx, c in enumerate(criteria, start=1):
        crit_blocks.append(
            f"{idx}. `{c.id}` — **{c.title}** (severity: `{c.severity}`)\n   {c.description}"
        )
    expected_ids = ", ".join(f'"{c.id}"' for c in criteria)
    return (
        f"{dossier}\n\n"
        "---\n\n"
        "## Rubric Criteria to Evaluate\n\n" + "\n\n".join(crit_blocks) + "\n\n"
        "## Required JSON Response Format\n"
        "Return ONLY a valid JSON object with this exact shape:\n"
        "```json\n"
        "{\n"
        '  "summary": "1-2 sentence overall pre-human review summary for this task.",\n'
        '  "criteria": [\n'
        "    {\n"
        '      "id": "<criterion_id>",\n'
        '      "outcome": "pass | fail | not_applicable",\n'
        '      "explanation": "Concise, concrete evidence-backed justification."\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```\n"
        f"Include an entry for EVERY criterion ID: [{expected_ids}]."
    )


def _format_individual_prompt(dossier: str, criterion: ReviewCriterion) -> str:
    return (
        f"{dossier}\n\n"
        "---\n\n"
        "## Rubric Criterion to Evaluate\n\n"
        f"- **ID:** `{criterion.id}`\n"
        f"- **Title:** {criterion.title}\n"
        f"- **Severity:** `{criterion.severity}`\n"
        f"- **Description:** {criterion.description}\n\n"
        "## Required JSON Response Format\n"
        "Return ONLY a valid JSON object with this exact shape:\n"
        "```json\n"
        "{\n"
        f'  "id": "{criterion.id}",\n'
        '  "outcome": "pass | fail | not_applicable",\n'
        '  "explanation": "Concise, concrete evidence-backed justification."\n'
        "}\n"
        "```"
    )


async def _call_model_text(model: Model, prompt: str) -> str:
    output = await model.generate(
        [
            ChatMessageSystem(content=REVIEW_SYSTEM_PROMPT),
            ChatMessageUser(content=prompt),
        ]
    )
    return output.completion or ""


async def _evaluate_batch(
    model: Model,
    dossier: str,
    criteria: Sequence[ReviewCriterion],
    *,
    max_retries: int,
    semaphore: asyncio.Semaphore,
) -> tuple[list[CriterionJudgment], str]:
    base_prompt = _format_batch_prompt(dossier, criteria)
    total_attempts = max_retries + 1
    last_response = ""
    for attempt in range(1, total_attempts + 1):
        prompt = (
            base_prompt
            if attempt == 1
            else (
                f"{base_prompt}\n\n"
                "IMPORTANT: Your previous response could not be parsed as the required JSON "
                "schema. Return ONLY a valid JSON object with `summary` and `criteria` covering "
                "every requested criterion ID, each with `outcome` in "
                '`["pass", "fail", "not_applicable"]` and a non-empty `explanation`.'
            )
        )
        async with semaphore:
            completion = await _call_model_text(model, prompt)
        last_response = completion
        parsed = _parse_batch_response(completion, criteria, attempt)
        if parsed is not None:
            return parsed
    raise ReviewJudgeError(
        f"Batch review judge returned unparseable JSON across {total_attempts} attempt(s); "
        f"last response: {last_response[:240]!r}",
        attempts=total_attempts,
        last_response=last_response,
    )


async def _evaluate_individual(
    model: Model,
    dossier: str,
    criterion: ReviewCriterion,
    *,
    max_retries: int,
    semaphore: asyncio.Semaphore,
) -> CriterionJudgment:
    base_prompt = _format_individual_prompt(dossier, criterion)
    total_attempts = max_retries + 1
    last_response = ""
    for attempt in range(1, total_attempts + 1):
        prompt = (
            base_prompt
            if attempt == 1
            else (
                f"{base_prompt}\n\n"
                "IMPORTANT: Your previous response could not be parsed as valid JSON. "
                f'Return ONLY a JSON object with `"id": "{criterion.id}"`, '
                '`"outcome"` in `["pass", "fail", "not_applicable"]`, and a non-empty '
                '`"explanation"`.'
            )
        )
        async with semaphore:
            completion = await _call_model_text(model, prompt)
        last_response = completion
        judgment = _parse_individual_response(completion, criterion, attempt)
        if judgment is not None:
            return judgment
    return CriterionJudgment(
        criterion_id=criterion.id,
        title=criterion.title,
        severity=criterion.severity,
        outcome="error",
        explanation=(
            f"Judge returned unparseable JSON across {total_attempts} attempt(s); "
            f"last response: {last_response[:200]!r}"
        ),
        attempts=total_attempts,
    )


def discover_task_records(
    *,
    targets: Sequence[str] | None = None,
    benchmarks: Sequence[str] | None = None,
    tiers: Sequence[str] | None = None,
    include_rubric: bool = True,
    include_multistep: bool = True,
    include_large_files: bool = True,
    max_data_size_mb: float | None = None,
    limit: int | None = None,
    tasks_dir: Path = TASKS_DIR,
) -> list[dict[str, Any]]:
    """Discover and filter LatchBioBench task JSON records by paths, IDs, or filters."""
    if max_data_size_mb is not None and max_data_size_mb < 0:
        raise ValueError(f"max_data_size_mb must be non-negative, got {max_data_size_mb!r}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit!r}")

    # Load from explicit file/directory paths if all targets are filesystem paths
    explicit_path_records: list[dict[str, Any]] = []
    id_patterns: list[str] = []
    for raw_target in targets or []:
        p = Path(raw_target)
        if p.is_file() and p.suffix == ".json":
            explicit_path_records.append(load_task_record(p))
        elif p.is_dir():
            json_files = sorted(p.rglob("*.json"))
            if not json_files:
                raise ValueError(f"No task .json files found under directory: {p}")
            for jf in json_files:
                explicit_path_records.append(load_task_record(jf))
        else:
            id_patterns.append(raw_target)

    requested_benchmarks: set[str] = set()
    for b in benchmarks or []:
        for piece in b.split(","):
            if piece.strip():
                norm = piece.strip().lower().replace("-", "_")
                requested_benchmarks.add(LatchBioBenchmark(norm).value)

    requested_tiers: set[str] = set()
    for t in tiers or []:
        for piece in t.split(","):
            if piece.strip():
                norm = piece.strip().lower().replace("-", "_")
                requested_tiers.add(LatchBioTier(norm).value)

    max_data_bytes = max_data_size_mb * 1_000_000 if max_data_size_mb is not None else None

    if explicit_path_records and not id_patterns:
        candidates = explicit_path_records
    else:
        manifest = load_manifest()
        candidates = []
        for entry in manifest["tasks"]:
            rel_path = str(entry["path"]).removeprefix("tasks/")
            candidates.append(load_task_record(tasks_dir / rel_path))
        if explicit_path_records:
            seen = {str(r.get("id")) for r in candidates}
            for rec in explicit_path_records:
                if str(rec.get("id")) not in seen:
                    candidates.append(rec)

    matched: list[dict[str, Any]] = []
    for rec in candidates:
        tid = str(rec.get("id") or "")
        bench = str(rec.get("benchmark") or "")
        tier = str(rec.get("tier") or "")

        if id_patterns:
            ok = any(
                pat in (tid, bench) or fnmatch.fnmatch(tid, pat) or pat.lower() in tid.lower()
                for pat in id_patterns
            )
            if not ok:
                continue
        if requested_benchmarks and bench not in requested_benchmarks:
            continue
        if requested_tiers and tier not in requested_tiers:
            continue
        if not include_rubric and rec.get("uses_rubric"):
            continue
        if not include_multistep and rec.get("is_multistep"):
            continue
        if not include_large_files and tid in LARGE_SPLIT_TASK_IDS:
            continue
        if max_data_bytes is not None and estimate_task_data_bytes(rec) > max_data_bytes:
            continue
        matched.append(rec)

    if not matched:
        raise ValueError("No LatchBioBench tasks matched the specified targets/filters.")

    if limit is not None:
        return matched[:limit]
    return matched


async def review_task_record(
    record: dict[str, Any],
    *,
    model: Model | str,
    rubric: ReviewRubric | None = None,
    mode: JudgeMode | None = None,
    include_lint: bool = True,
    max_retries: int = DEFAULT_REVIEW_RETRIES,
    semaphore: asyncio.Semaphore | None = None,
) -> TaskReviewResult:
    """Run automated LLM pre-review (plus optional static lint) on one task record."""
    active_rubric = rubric or load_rubric(DEFAULT_TASK_RUBRIC_PATH)
    effective_mode: JudgeMode = mode or active_rubric.default_mode
    resolved_model = resolve_review_model(model)
    sem = semaphore or asyncio.Semaphore(DEFAULT_MAX_CONCURRENCY)

    task_id = str(record.get("id") or "<unknown>")
    benchmark = str(record.get("benchmark") or "<unknown>")
    tier = str(record.get("tier") or "<unknown>")

    lint_res: TaskLintResult | None = await lint_task_record_async(record) if include_lint else None
    dossier = build_task_dossier(record, lint_result=lint_res)

    applicable: list[ReviewCriterion] = []
    pre_filled: dict[str, CriterionJudgment] = {}
    for crit in active_rubric.criteria:
        if crit.is_applicable(record):
            applicable.append(crit)
        else:
            pre_filled[crit.id] = CriterionJudgment(
                criterion_id=crit.id,
                title=crit.title,
                severity=crit.severity,
                outcome="not_applicable",
                explanation=(
                    f"Skipped automatically: applicable_when={crit.applicable_when!r} "
                    "does not match this task."
                ),
                attempts=0,
            )

    summary = ""
    task_error: str | None = None
    evaluated_map: dict[str, CriterionJudgment] = {}

    if applicable:
        if effective_mode == "batch":
            try:
                batch_judgments, summary = await _evaluate_batch(
                    resolved_model,
                    dossier,
                    applicable,
                    max_retries=max_retries,
                    semaphore=sem,
                )
                for j in batch_judgments:
                    evaluated_map[j.criterion_id] = j
            except ReviewJudgeError as exc:
                task_error = str(exc)
                for crit in applicable:
                    evaluated_map[crit.id] = CriterionJudgment(
                        criterion_id=crit.id,
                        title=crit.title,
                        severity=crit.severity,
                        outcome="error",
                        explanation=task_error,
                        attempts=exc.attempts,
                    )
        else:
            ind_results = await asyncio.gather(
                *[
                    _evaluate_individual(
                        resolved_model,
                        dossier,
                        crit,
                        max_retries=max_retries,
                        semaphore=sem,
                    )
                    for crit in applicable
                ]
            )
            for j in ind_results:
                evaluated_map[j.criterion_id] = j
            failed_ids = [j.criterion_id for j in ind_results if j.outcome == "fail"]
            err_ids = [j.criterion_id for j in ind_results if j.outcome == "error"]
            if err_ids:
                summary = f"Judge error on criterion(s): {', '.join(err_ids)}."
            elif failed_ids:
                summary = f"Failed {len(failed_ids)} criterion(s): {', '.join(failed_ids)}."
            else:
                summary = f"All {len(ind_results)} applicable criteria passed."

    ordered_judgments: list[CriterionJudgment] = []
    for crit in active_rubric.criteria:
        if crit.id in pre_filled:
            ordered_judgments.append(pre_filled[crit.id])
        else:
            ordered_judgments.append(evaluated_map[crit.id])

    return TaskReviewResult(
        task_id=task_id,
        benchmark=benchmark,
        tier=tier,
        judgments=tuple(ordered_judgments),
        summary=summary,
        lint_result=lint_res,
        error=task_error,
    )


async def review_submission(
    *,
    model: Model | str,
    rubric: ReviewRubric | None = None,
    mode: JudgeMode | None = None,
    lint_results: list[TaskLintResult] | None = None,
    repo_root: Path | None = None,
    max_retries: int = DEFAULT_REVIEW_RETRIES,
    semaphore: asyncio.Semaphore | None = None,
) -> TaskReviewResult:
    """Run package-level LLM pre-review against the inspect_evals submission rubric."""
    active_rubric = rubric or load_rubric(DEFAULT_SUBMISSION_RUBRIC_PATH)
    effective_mode: JudgeMode = mode or active_rubric.default_mode
    resolved_model = resolve_review_model(model)
    sem = semaphore or asyncio.Semaphore(DEFAULT_MAX_CONCURRENCY)

    dossier = build_submission_dossier(repo_root=repo_root, lint_results=lint_results)
    criteria = active_rubric.criteria
    summary = ""
    task_error: str | None = None
    judgments: list[CriterionJudgment] = []

    if effective_mode == "batch":
        try:
            judgments, summary = await _evaluate_batch(
                resolved_model,
                dossier,
                criteria,
                max_retries=max_retries,
                semaphore=sem,
            )
        except ReviewJudgeError as exc:
            task_error = str(exc)
            judgments = [
                CriterionJudgment(
                    criterion_id=c.id,
                    title=c.title,
                    severity=c.severity,
                    outcome="error",
                    explanation=task_error,
                    attempts=exc.attempts,
                )
                for c in criteria
            ]
    else:
        judgments = list(
            await asyncio.gather(
                *[
                    _evaluate_individual(
                        resolved_model,
                        dossier,
                        c,
                        max_retries=max_retries,
                        semaphore=sem,
                    )
                    for c in criteria
                ]
            )
        )
        failed_ids = [j.criterion_id for j in judgments if j.outcome == "fail"]
        summary = (
            f"Submission failed {len(failed_ids)} criterion(s): {', '.join(failed_ids)}."
            if failed_ids
            else "All inspect_evals submission criteria passed."
        )

    return TaskReviewResult(
        task_id="latchbiobench::inspect_eval_submission",
        benchmark="submission",
        tier="package",
        judgments=tuple(judgments),
        summary=summary,
        lint_result=None,
        error=task_error,
    )


async def review_tasks(
    records: Sequence[dict[str, Any]],
    *,
    model: Model | str,
    rubric: ReviewRubric | None = None,
    mode: JudgeMode | None = None,
    include_lint: bool = True,
    include_submission: bool = False,
    submission_rubric: ReviewRubric | None = None,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    max_retries: int = DEFAULT_REVIEW_RETRIES,
    on_task_complete: Callable[[int, int, TaskReviewResult], None] | None = None,
) -> ReviewReport:
    """Grade all selected LatchBioBench tasks asynchronously and aggregate the report."""
    active_rubric = rubric or load_rubric(DEFAULT_TASK_RUBRIC_PATH)
    effective_mode: JudgeMode = mode or active_rubric.default_mode
    resolved_model = resolve_review_model(model)
    sem = asyncio.Semaphore(max(1, max_concurrency))
    total = len(records)
    completed = 0

    async def _run_one(idx: int, rec: dict[str, Any]) -> tuple[int, TaskReviewResult]:
        nonlocal completed
        res = await review_task_record(
            rec,
            model=resolved_model,
            rubric=active_rubric,
            mode=effective_mode,
            include_lint=include_lint,
            max_retries=max_retries,
            semaphore=sem,
        )
        completed += 1
        if on_task_complete is not None:
            on_task_complete(completed, total, res)
        return idx, res

    indexed_results = await asyncio.gather(*[_run_one(i, r) for i, r in enumerate(records)])
    indexed_results.sort(key=lambda pair: pair[0])
    ordered_results = tuple(res for _, res in indexed_results)

    sub_result: TaskReviewResult | None = None
    if include_submission:
        lint_list = [r.lint_result for r in ordered_results if r.lint_result is not None]
        sub_result = await review_submission(
            model=resolved_model,
            rubric=submission_rubric,
            mode=effective_mode,
            lint_results=lint_list or None,
            max_retries=max_retries,
            semaphore=sem,
        )

    return ReviewReport(
        rubric_name=active_rubric.name,
        rubric_version=active_rubric.version,
        model=str(resolved_model),
        mode=effective_mode,
        created_at=datetime.now(UTC).isoformat(),
        results=ordered_results,
        submission_result=sub_result,
    )
