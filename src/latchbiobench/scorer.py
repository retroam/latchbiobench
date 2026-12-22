"""LatchBioBench scorer — file-based JSON extraction with deterministic & rubric grading."""

from __future__ import annotations

import json
from typing import Any

from inspect_ai.model import Model, get_model
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox

from latchbiobench.graders import evaluate_task_graders


def _candidate_answer_paths(answer_file: str, workdir: str) -> list[str]:
    """Return ordered sandbox paths to check for the agent's JSON answer file."""
    if answer_file.startswith("/"):
        return [answer_file]
    candidates = [answer_file]
    prefixed = f"{workdir.rstrip('/')}/{answer_file}"
    if prefixed not in candidates:
        candidates.append(prefixed)
    # Also accept the alternate LatchBio answer filename as a fallback only if
    # the primary filename is absent? No — match upstream strict contract:
    # each task specifies its exact expected answer filename.
    return candidates


async def _read_answer_json(
    answer_file: str, workdir: str
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    sbx = sandbox()
    last_error = f"Agent did not create {answer_file}"
    for path in _candidate_answer_paths(answer_file, workdir):
        try:
            contents = await sbx.read_file(path)
        except (FileNotFoundError, PermissionError, OSError):
            continue
        if contents is None:
            continue
        try:
            parsed = json.loads(contents)
        except json.JSONDecodeError as exc:
            return None, f"{path} exists but is not valid JSON: {exc}", path
        if not isinstance(parsed, dict):
            return None, f"{path} exists but does not contain a JSON object", path
        return parsed, None, path
    return None, last_error, None


@scorer(metrics=[accuracy(), stderr()])
def latchbiobench_scorer(
    rubric_model: Model | str | None = None,
) -> Scorer:
    """Score LatchBioBench outputs using deterministic and/or Inspect model-graded rubrics.

    Answers are read exclusively from the task's expected JSON answer file inside
    the sandbox (``eval_answer.json``, ``analysis_output.json``, or
    ``/var/lib/multistep/eval_answer.json`` for multistep tasks). No text-parsing
    fallback is used.

    Args:
        rubric_model: Optional Inspect model name or ``Model`` instance used to
            grade LLM-rubric tasks (``dietbench``, ``autoimmunitybench``,
            ``peptide_discovery_txbench``, ``cvdbench``). Defaults to Inspect's
            ``"grader"`` model role (``--model-role grader=...``).
    """

    async def score(state: TaskState, _target: Target) -> Score:
        message_count = len(state.messages)
        benchmark = state.metadata.get("benchmark")
        tier = state.metadata.get("tier")
        answer_file = str(state.metadata.get("answer_file", "eval_answer.json"))
        workdir = str(state.metadata.get("workdir", "/workspace"))

        def _error_score(error: str, explanation: str, answer: str = "") -> Score:
            return Score(
                value=INCORRECT,
                answer=answer,
                explanation=explanation,
                metadata={
                    "error": error,
                    "benchmark": benchmark,
                    "tier": tier,
                    "message_count": message_count,
                },
            )

        parsed_answer, parse_error, found_path = await _read_answer_json(
            answer_file, workdir
        )
        if parsed_answer is None:
            return _error_score(
                "missing_answer_json",
                parse_error or f"Agent did not create {answer_file}",
            )

        answer_str = json.dumps(parsed_answer, sort_keys=True)
        grader_payload = state.metadata.get("grader")
        graders_payload = state.metadata.get("graders")
        scoring_payload = state.metadata.get("scoring")

        if grader_payload is None and not graders_payload:
            return _error_score(
                "missing_grader_metadata",
                "Sample is missing grader metadata.",
                answer_str,
            )

        resolved_judge: Model | None = None
        if state.metadata.get("uses_rubric"):
            if isinstance(rubric_model, Model):
                resolved_judge = rubric_model
            elif isinstance(rubric_model, str):
                resolved_judge = get_model(rubric_model)
            else:
                resolved_judge = get_model(role="grader", required=True)

        try:
            result = await evaluate_task_graders(
                parsed_answer,
                grader=grader_payload if isinstance(grader_payload, dict) else None,
                graders=graders_payload if isinstance(graders_payload, list) else None,
                scoring=scoring_payload if isinstance(scoring_payload, dict) else None,
                judge_model=resolved_judge,
            )
        except ValueError as exc:
            return _error_score(
                "grader_error",
                f"Grader execution error: {exc}",
                answer_str,
            )

        return Score(
            value=CORRECT if result.passed else INCORRECT,
            answer=answer_str,
            explanation=result.reasoning,
            metadata={
                "benchmark": benchmark,
                "tier": tier,
                "answer_path": found_path,
                "passed": result.passed,
                "normalized_score": result.normalized_score(),
                "grader_types": state.metadata.get("grader_types", []),
                "grader_metrics": result.metrics,
                "parsed_answer": parsed_answer,
                "message_count": message_count,
            },
        )

    return score  # type: ignore[return-value]


__all__ = ["latchbiobench_scorer"]
