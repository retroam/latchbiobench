"""Base types and helpers for LatchBioBench deterministic and rubric graders.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Any


class _Missing:
    """Sentinel distinguishing an omitted answer field from an explicit JSON null."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<missing>"

    def __bool__(self) -> bool:
        return False


MISSING = _Missing()


def normalize_score(score: float, score_max: float) -> float:
    """Normalize a raw grader score onto the bounded ``[0, 1]`` reward surface."""
    if not math.isfinite(score) or not math.isfinite(score_max) or score_max <= 0.0:
        return 0.0
    return min(1.0, max(0.0, score / score_max))


@dataclass
class GraderResult:
    """Result of grading a single agent answer against a grader specification."""

    passed: bool
    metrics: dict[str, Any]
    reasoning: str
    agent_answer: dict[str, Any] | None
    score: float = 0.0
    field_scores: dict[str, float] = field(default_factory=dict)
    score_max: float = 1.0

    def normalized_score(self) -> float:
        """Return bounded normalized score in ``[0, 1]``."""
        return normalize_score(float(self.score), float(self.score_max))


def configuration_error_result(
    agent_answer: object,
    grader_name: str,
    reason: str,
) -> GraderResult:
    """Return a fail-closed result for an invalid static grader specification."""
    return GraderResult(
        passed=False,
        metrics={"configuration_error": reason},
        reasoning=f"{grader_name}: CONFIGURATION ERROR\n\n  x {reason}",
        agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
        score=0.0,
        field_scores={},
    )


def get_nested_value(obj: dict[str, Any], key: str) -> tuple[Any, bool]:
    """Return a value addressed by a plain or dotted key path."""
    if "." not in key:
        return obj.get(key), key in obj
    parts = key.split(".")
    current: Any = obj
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return None, False
        current = current[part]
    return current, True


class BinaryGrader(abc.ABC):
    """Base class for deterministic pass/fail graders."""

    @abc.abstractmethod
    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        """Evaluate a parsed agent answer against grader configuration."""
        ...
