"""Exact list cardinality checks for marker-gene and label-set graders.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ListCardinality:
    """Outcome of validating an optional exact-length contract on a string list."""

    expected_count: int | None
    submitted_count: int
    unique_count: int
    passed: bool
    configuration_error: str | None = None


def check_list_cardinality(items: list[str], expected_count_value: object) -> ListCardinality:
    """Validate that a list has exactly ``expected_count_value`` unique elements."""
    submitted_count = len(items)
    unique_count = len(set(items))

    if expected_count_value is None:
        return ListCardinality(
            expected_count=None,
            submitted_count=submitted_count,
            unique_count=unique_count,
            passed=True,
        )

    if (
        not isinstance(expected_count_value, int)
        or isinstance(expected_count_value, bool)
        or expected_count_value < 0
    ):
        return ListCardinality(
            expected_count=None,
            submitted_count=submitted_count,
            unique_count=unique_count,
            passed=False,
            configuration_error=(
                f"expected_count must be a non-negative integer, got {expected_count_value!r}"
            ),
        )

    return ListCardinality(
        expected_count=expected_count_value,
        submitted_count=submitted_count,
        unique_count=unique_count,
        passed=(submitted_count == expected_count_value and unique_count == expected_count_value),
    )
