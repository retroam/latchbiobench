"""Multiple-choice grader.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

import math
from typing import Any

from latchbiobench.graders.base import (
    BinaryGrader,
    GraderResult,
    configuration_error_result,
)


def _normalize_choice(value: object) -> str | None:
    if isinstance(value, str):
        normalized = value.strip().upper()
        return normalized or None
    if isinstance(value, bool):
        return str(value).upper()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value.is_integer():
            return str(int(value))
        return str(value).upper()
    return None


def _normalize_correct_answers(
    config: dict[str, Any],
) -> tuple[list[str] | None, str | None]:
    has_single = "correct_answer" in config
    has_multiple = "correct_answers" in config
    if has_single == has_multiple:
        return None, "Configure exactly one of correct_answer or correct_answers"

    if has_multiple:
        raw_answers = config["correct_answers"]
        if not isinstance(raw_answers, list) or not raw_answers:
            return None, "correct_answers must be a non-empty list of JSON scalars"
    else:
        raw_answers = [config["correct_answer"]]

    correct_answers: list[str] = []
    for raw_answer in raw_answers:
        normalized = _normalize_choice(raw_answer)
        if normalized is None:
            return None, "Correct answers must be non-empty, finite JSON scalars"
        correct_answers.append(normalized)
    return correct_answers, None


class MultipleChoiceGrader(BinaryGrader):
    """Case-insensitive multiple-choice scalar comparison grader."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        if not isinstance(config, dict):
            return configuration_error_result(
                agent_answer, "Multiple Choice", "config must be an object"
            )
        correct_answers, config_error = _normalize_correct_answers(config)
        if correct_answers is None:
            return configuration_error_result(
                agent_answer, "Multiple Choice", config_error or "Invalid config"
            )
        if not isinstance(agent_answer, dict):
            return GraderResult(
                passed=False,
                metrics={},
                reasoning="Multiple Choice: FAIL\n\n  x Agent answer must be an object",
                agent_answer=None,
                score=0.0,
            )

        answer_field = str(config.get("answer_field", "answer"))
        if answer_field not in agent_answer:
            return GraderResult(
                passed=False,
                metrics={},
                reasoning=f"Agent answer missing required field: {answer_field}",
                agent_answer=agent_answer,
                score=0.0,
            )

        agent_choice = _normalize_choice(agent_answer[answer_field])
        if agent_choice is None:
            return GraderResult(
                passed=False,
                metrics={
                    "correct_answers": correct_answers,
                    "agent_answer": agent_answer[answer_field],
                },
                reasoning="Multiple Choice: FAIL\n\n  x Agent answer must be a non-empty JSON scalar",
                agent_answer=agent_answer,
                score=0.0,
            )

        passed = agent_choice in correct_answers
        display_correct: Any = correct_answers[0] if len(correct_answers) == 1 else correct_answers
        metrics = {
            "correct_answers": correct_answers,
            "agent_answer": agent_choice,
        }
        reasoning = (
            f"Multiple Choice: PASS\n\n  + Agent answered: {agent_choice} (correct)"
            if passed
            else f"Multiple Choice: FAIL\n\n  x Agent answered: {agent_choice}\n    Correct answer(s): {display_correct}"
        )
        return GraderResult(
            passed=passed,
            metrics=metrics,
            reasoning=reasoning,
            agent_answer=agent_answer,
            score=1.0 if passed else 0.0,
        )
