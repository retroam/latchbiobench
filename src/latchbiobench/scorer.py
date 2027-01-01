"""LatchBioBench scorer — file-based JSON extraction with deterministic & rubric grading."""

from __future__ import annotations

import errno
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
from latchbiobench.multistep import (
    MULTISTEP_STATUS_STORE_KEY,
    MULTISTEP_SUBMISSIONS_STORE_KEY,
)


def _candidate_answer_paths(answer_file: str, workdir: str) -> list[str]:
    """Return ordered sandbox paths to check for the agent's JSON answer file."""
    if answer_file.startswith("/"):
        return [answer_file]
    candidates = [answer_file]
    prefixed = f"{workdir.rstrip('/')}/{answer_file}"
    if prefixed not in candidates:
        candidates.append(prefixed)
    # Match upstream strict contract: each task specifies its exact expected filename.
    return candidates


_AGENT_READ_ERRNOS = frozenset({errno.ENOENT, errno.EISDIR, errno.EACCES, errno.ENOTDIR})


async def _read_answer_json(
    answer_file: str, workdir: str
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    sbx = sandbox()
    last_error = f"Agent did not create {answer_file}"
    for path in _candidate_answer_paths(answer_file, workdir):
        try:
            contents = await sbx.read_file(path)
        except FileNotFoundError:
            continue
        except (IsADirectoryError, PermissionError, NotADirectoryError) as exc:
            last_error = f"{path} could not be read: {exc}"
            continue
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                continue
            if exc.errno in _AGENT_READ_ERRNOS:
                last_error = f"{path} could not be read: {exc}"
                continue
            raise
        except UnicodeDecodeError as exc:
            return None, f"{path} exists but is not valid UTF-8 JSON: {exc}", path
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

    Single-step answers are read exclusively from the task's expected JSON answer
    file inside the sandbox (``eval_answer.json`` or ``analysis_output.json``).
    Multistep answers are read exclusively from the evaluator-controlled snapshot
    stored in ``state.store`` by ``multistep_aware_solver`` before later steps'
    data were released (never from the agent-writable sandbox file). No
    text-parsing fallback is used.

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
        is_multistep = bool(state.metadata.get("is_multistep"))

        def _error_score(
            error: str,
            explanation: str,
            answer: str = "",
            extra_metadata: dict[str, Any] | None = None,
        ) -> Score:
            meta: dict[str, Any] = {
                "error": error,
                "benchmark": benchmark,
                "tier": tier,
                "message_count": message_count,
            }
            if extra_metadata:
                meta.update(extra_metadata)
            return Score(
                value=INCORRECT,
                answer=answer,
                explanation=explanation,
                metadata=meta,
            )

        ms_status: dict[str, Any] | None = None
        if is_multistep:
            raw_status = state.store.get(MULTISTEP_STATUS_STORE_KEY)
            ms_status = raw_status if isinstance(raw_status, dict) else None
            raw_submissions = state.store.get(MULTISTEP_SUBMISSIONS_STORE_KEY)
            recorded_submissions = raw_submissions if isinstance(raw_submissions, dict) else None

            if ms_status is not None and ms_status.get("terminated_early"):
                partial_str = (
                    json.dumps(recorded_submissions, sort_keys=True) if recorded_submissions else ""
                )
                return _error_score(
                    "incomplete_multistep_submission",
                    str(
                        ms_status.get("termination_reason")
                        or "Multistep sample terminated early without a valid submission."
                    ),
                    answer=partial_str,
                    extra_metadata={
                        "multistep_status": ms_status,
                        "parsed_answer": recorded_submissions or {},
                    },
                )

            if not recorded_submissions:
                return _error_score(
                    "missing_multistep_submission",
                    "No evaluator-recorded multistep submissions found in task store.",
                    extra_metadata={"multistep_status": ms_status},
                )

            expected_steps = ms_status.get("expected_steps") if ms_status is not None else None
            if isinstance(expected_steps, int) and len(recorded_submissions) < expected_steps:
                return _error_score(
                    "incomplete_multistep_submission",
                    (
                        f"Only {len(recorded_submissions)} of {expected_steps} "
                        "multistep submissions were recorded."
                    ),
                    answer=json.dumps(recorded_submissions, sort_keys=True),
                    extra_metadata={
                        "multistep_status": ms_status,
                        "parsed_answer": recorded_submissions,
                    },
                )

            parsed_answer: dict[str, Any] = recorded_submissions
            found_path: str | None = f"store:{MULTISTEP_SUBMISSIONS_STORE_KEY}"
        else:
            parsed_from_sandbox, parse_error, found_path = await _read_answer_json(
                answer_file, workdir
            )
            if parsed_from_sandbox is None:
                return _error_score(
                    "missing_answer_json",
                    parse_error or f"Agent did not create {answer_file}",
                )
            parsed_answer = parsed_from_sandbox

        answer_str = json.dumps(parsed_answer, sort_keys=True)
        grader_payload = state.metadata.get("grader")
        graders_payload = state.metadata.get("graders")
        scoring_payload = state.metadata.get("scoring")

        if grader_payload is None and not graders_payload:
            raise ValueError("Sample is missing grader metadata.")

        resolved_judge: Model | None = None
        if state.metadata.get("uses_rubric"):
            if isinstance(rubric_model, Model):
                resolved_judge = rubric_model
            elif isinstance(rubric_model, str):
                # Resolve string models through Inspect's get_model() so rubric
                # calls emit model events.
                resolved_judge = get_model(rubric_model)
            else:
                resolved_judge = get_model(role="grader", required=True)

        # Propagate evaluator/grader errors (e.g. ValueError for invalid grader
        # configuration and RubricGradingError for persistent judge verdict
        # failures) as Inspect grading errors instead of scoring INCORRECT.
        result = await evaluate_task_graders(
            parsed_answer,
            grader=grader_payload if isinstance(grader_payload, dict) else None,
            graders=graders_payload if isinstance(graders_payload, list) else None,
            scoring=scoring_payload if isinstance(scoring_payload, dict) else None,
            judge_model=resolved_judge,
        )

        score_metadata: dict[str, Any] = {
            "benchmark": benchmark,
            "tier": tier,
            "answer_path": found_path,
            "passed": result.passed,
            "normalized_score": result.normalized_score(),
            "grader_types": state.metadata.get("grader_types", []),
            "grader_metrics": result.metrics,
            "parsed_answer": parsed_answer,
            "message_count": message_count,
        }
        if is_multistep:
            score_metadata["multistep_status"] = ms_status

        return Score(
            value=CORRECT if result.passed else INCORRECT,
            answer=answer_str,
            explanation=result.reasoning,
            metadata=score_metadata,
        )

    return score  # type: ignore[return-value]


__all__ = ["latchbiobench_scorer"]
