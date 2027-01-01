"""Numeric tolerance and numeric range graders.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

import math
from typing import Any

from latchbiobench.graders.base import (
    BinaryGrader,
    GraderResult,
    configuration_error_result,
    get_nested_value,
)
from latchbiobench.graders.number_contract import is_finite_number


def _json_safe_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: (None if isinstance(value, float) and not math.isfinite(value) else value)
        for key, value in metrics.items()
    }


def _validate_ground_truth(ground_truth: object) -> str | None:
    if not isinstance(ground_truth, dict) or len(ground_truth) == 0:
        return "ground_truth must be a non-empty object"
    for field, expected in ground_truth.items():
        if not isinstance(field, str) or field.strip() == "":
            return "ground_truth field names must be non-empty strings"
        if not is_finite_number(expected):
            return f"ground_truth[{field!r}] must be a finite number"
    return None


def _validate_tolerance_entry(entry: object, location: str) -> str | None:
    if not isinstance(entry, dict):
        return f"{location} must be an object"
    tolerance_type = entry.get("type", "absolute")
    if not isinstance(tolerance_type, str) or tolerance_type not in {
        "absolute",
        "relative",
        "min",
        "max",
    }:
        return f"{location}.type must be one of absolute/relative/min/max, got {tolerance_type!r}"

    if "min_value" in entry and not is_finite_number(entry["min_value"]):
        return f"{location}.min_value must be a finite number"
    if "max_value" in entry and not is_finite_number(entry["max_value"]):
        return f"{location}.max_value must be a finite number"
    if (
        "min_value" in entry
        and "max_value" in entry
        and float(entry["min_value"]) > float(entry["max_value"])
    ):
        return f"{location}.min_value must be <= max_value"
    if "integer" in entry and not isinstance(entry["integer"], bool):
        return f"{location}.integer must be a boolean"

    has_value = "value" in entry
    has_lower = "lower" in entry
    has_upper = "upper" in entry
    if tolerance_type == "absolute":
        if has_lower != has_upper:
            return f"{location} must configure both lower and upper together"
        if has_lower:
            for key in ("lower", "upper"):
                value = entry[key]
                if not is_finite_number(value) or float(value) < 0.0:
                    return f"{location}.{key} must be a finite non-negative number"
            return None
        if not has_value:
            return None
    elif has_lower or has_upper:
        return f"{location}.lower/upper are only valid for absolute tolerance"

    if not has_value:
        return f"{location}.value is required for {tolerance_type} tolerance"
    value = entry["value"]
    if not is_finite_number(value):
        return f"{location}.value must be a finite number"
    if tolerance_type in {"absolute", "relative"} and float(value) < 0.0:
        return f"{location}.value must be a finite non-negative number"
    return None


def _validate_tolerances(tolerances: object) -> str | None:
    if not isinstance(tolerances, dict):
        return "tolerances must be an object"
    if len(tolerances) == 0:
        return None
    if "type" in tolerances:
        return _validate_tolerance_entry(tolerances, "tolerances")
    for field, entry in tolerances.items():
        if not isinstance(field, str) or field.strip() == "":
            return "tolerance field names must be non-empty strings"
        error = _validate_tolerance_entry(entry, f"tolerances[{field!r}]")
        if error is not None:
            return error
    return None


def _validate_ranges(ground_truth: dict[str, Any], ranges: object) -> str | None:
    if not isinstance(ranges, dict) or len(ranges) == 0:
        return "ranges must be a non-empty object"
    for field, expected in ground_truth.items():
        if field not in ranges:
            return f"ranges is missing the configured ground-truth field {field!r}"
        range_config = ranges[field]
        if not isinstance(range_config, dict):
            return f"ranges[{field!r}] must be an object"
        minimum = range_config.get("min")
        maximum = range_config.get("max")
        if not is_finite_number(minimum):
            return f"ranges[{field!r}].min must be a finite number"
        if not is_finite_number(maximum):
            return f"ranges[{field!r}].max must be a finite number"
        if float(minimum) >= float(maximum):
            return f"ranges[{field!r}] must define min < max"
        if not float(minimum) < float(expected) < float(maximum):
            return f"ground_truth[{field!r}] must lie inside its configured open interval"
    return None


def _invalid_agent_answer(agent_answer: object, grader_name: str, reason: str) -> GraderResult:
    return GraderResult(
        passed=False,
        metrics={},
        reasoning=f"{grader_name}: FAIL\n\n  x {reason}",
        agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
        score=0.0,
        field_scores={},
    )


class NumericToleranceGrader(BinaryGrader):
    """Compare numeric fields against ground truth with absolute/relative/bound tolerances."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        if not isinstance(config, dict):
            return configuration_error_result(
                agent_answer, "Numeric Tolerance Check", "config must be an object"
            )
        ground_truth = config.get("ground_truth", {})
        tolerances = config.get("tolerances", config.get("tolerance", {}))

        configuration_error = _validate_ground_truth(ground_truth)
        if configuration_error is None:
            configuration_error = _validate_tolerances(tolerances)
        if configuration_error is not None:
            return configuration_error_result(
                agent_answer, "Numeric Tolerance Check", configuration_error
            )
        if not isinstance(agent_answer, dict):
            return _invalid_agent_answer(
                agent_answer,
                "Numeric Tolerance Check",
                "agent answer must be an object",
            )

        assert isinstance(ground_truth, dict)
        assert isinstance(tolerances, dict)

        metrics: dict[str, Any] = {}
        all_pass = True
        failures: list[str] = []

        for field, expected_value in ground_truth.items():
            actual_value, found = get_nested_value(agent_answer, field)
            if not found:
                all_pass = False
                failures.append(f"Missing field: {field}")
                continue

            if isinstance(actual_value, str):
                try:
                    actual_value = float(actual_value)
                except (OverflowError, ValueError):
                    all_pass = False
                    failures.append(f"{field}: cannot parse '{actual_value}' as number")
                    continue

            if actual_value is None:
                all_pass = False
                failures.append(f"{field}: got null/None value")
                metrics[f"{field}_actual"] = None
                metrics[f"{field}_expected"] = expected_value
                metrics[f"{field}_error"] = float("inf")
                metrics[f"{field}_pass"] = False
                continue

            if not is_finite_number(actual_value):
                all_pass = False
                failures.append(f"{field}: expected a finite numeric value")
                metrics[f"{field}_actual"] = actual_value
                metrics[f"{field}_expected"] = expected_value
                metrics[f"{field}_error"] = float("inf")
                metrics[f"{field}_pass"] = False
                continue

            actual_f = float(actual_value)
            expected_f = float(expected_value)
            tolerance_config = tolerances.get(field, {"type": "absolute", "value": 0})
            if "type" in tolerances and (
                (not isinstance(tolerances.get(field), dict) and field not in tolerances)
                or "value" not in tolerances.get(field, {})
            ):
                tolerance_config = tolerances

            tolerance_type = tolerance_config.get("type", "absolute")
            has_asymmetric = "lower" in tolerance_config and "upper" in tolerance_config
            tolerance_value = float(tolerance_config.get("value", 0))
            tolerance_lower = float(tolerance_config.get("lower", tolerance_value))
            tolerance_upper = float(tolerance_config.get("upper", tolerance_value))

            if tolerance_type == "absolute":
                if has_asymmetric:
                    within_tolerance = (
                        (expected_f - tolerance_lower) <= actual_f <= (expected_f + tolerance_upper)
                    )
                    error = actual_f - expected_f
                else:
                    within_tolerance = abs(actual_f - expected_f) <= tolerance_value
                    error = abs(actual_f - expected_f)
            elif tolerance_type == "relative":
                relative_error = (
                    abs(actual_f - expected_f) / abs(expected_f)
                    if expected_f != 0
                    else (0.0 if actual_f == 0 else float("inf"))
                )
                within_tolerance = relative_error <= tolerance_value
                error = relative_error
            elif tolerance_type == "min":
                within_tolerance = actual_f >= tolerance_value
                error = tolerance_value - actual_f if actual_f < tolerance_value else 0.0
            elif tolerance_type == "max":
                within_tolerance = actual_f <= tolerance_value
                error = actual_f - tolerance_value if actual_f > tolerance_value else 0.0
            else:
                within_tolerance = False
                error = float("inf")

            constraint_errors: list[str] = []
            if "min_value" in tolerance_config and actual_f < float(tolerance_config["min_value"]):
                constraint_errors.append(
                    f"must be >= {tolerance_config['min_value']}, got {actual_value}"
                )
            if "max_value" in tolerance_config and actual_f > float(tolerance_config["max_value"]):
                constraint_errors.append(
                    f"must be <= {tolerance_config['max_value']}, got {actual_value}"
                )
            if tolerance_config.get("integer") and not actual_f.is_integer():
                constraint_errors.append(f"must be an integer, got {actual_value}")
            if constraint_errors:
                within_tolerance = False

            metrics[f"{field}_actual"] = actual_value
            metrics[f"{field}_expected"] = expected_value
            metrics[f"{field}_error"] = error
            metrics[f"{field}_pass"] = within_tolerance

            if not within_tolerance:
                all_pass = False
                if constraint_errors:
                    failures.append(f"{field}: {'; '.join(constraint_errors)}")
                elif tolerance_type == "min":
                    failures.append(
                        f"{field}: {actual_value} (minimum required: {tolerance_value})"
                    )
                elif tolerance_type == "max":
                    failures.append(f"{field}: {actual_value} (maximum allowed: {tolerance_value})")
                elif has_asymmetric:
                    failures.append(
                        f"{field}: {actual_value} vs {expected_value} "
                        f"(allowed: -{tolerance_lower}/+{tolerance_upper})"
                    )
                else:
                    failures.append(
                        f"{field}: {actual_value} vs {expected_value} "
                        f"(error: {error:.4f}, tolerance: {tolerance_value})"
                    )

        reasoning = self._format_reasoning(ground_truth, tolerances, metrics, failures, all_pass)
        total_fields = len(ground_truth)
        fields_passed = sum(1 for field in ground_truth if metrics.get(f"{field}_pass", False))
        score = fields_passed / total_fields if total_fields > 0 else 0.0
        field_scores = {
            field: float(bool(metrics.get(f"{field}_pass", False))) for field in ground_truth
        }
        return GraderResult(
            passed=all_pass,
            metrics=_json_safe_metrics(metrics),
            reasoning=reasoning,
            agent_answer=agent_answer,
            score=score,
            field_scores=field_scores,
        )

    def _format_reasoning(
        self,
        ground_truth: dict[str, Any],
        tolerances: dict[str, Any],
        metrics: dict[str, Any],
        failures: list[str],
        passed: bool,
    ) -> str:
        lines = [f"Numeric Tolerance Check: {'PASS' if passed else 'FAIL'}", ""]
        for field in ground_truth:
            if f"{field}_actual" in metrics:
                actual = metrics[f"{field}_actual"]
                expected = metrics[f"{field}_expected"]
                error = metrics[f"{field}_error"]
                field_pass = metrics[f"{field}_pass"]
                check = "+" if field_pass else "x"
                tolerance_config = tolerances.get(field, {})
                if not isinstance(tolerance_config, dict):
                    tolerance_config = {}
                tolerance_type = tolerance_config.get("type", "absolute")
                has_asymmetric = "lower" in tolerance_config and "upper" in tolerance_config
                if tolerance_type == "min":
                    tol_val = tolerance_config.get("value", expected)
                    lines.append(f"  {check} {field}: {actual} (minimum: {tol_val})")
                elif tolerance_type == "max":
                    tol_val = tolerance_config.get("value", expected)
                    lines.append(f"  {check} {field}: {actual} (maximum: {tol_val})")
                elif has_asymmetric:
                    lines.append(
                        f"  {check} {field}: {actual} vs {expected} "
                        f"(allowed: -{tolerance_config['lower']}/+{tolerance_config['upper']})"
                    )
                else:
                    lines.append(f"  {check} {field}: {actual} vs {expected} (error: {error:.4f})")
        if not passed and failures:
            lines.extend(["", "Failures:"])
            lines.extend(f"  - {failure}" for failure in failures)
        return "\n".join(lines)


class NumericRangeGrader(BinaryGrader):
    """Compare numeric fields against strict open intervals ``(min, max)``."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        if not isinstance(config, dict):
            return configuration_error_result(
                agent_answer, "Numeric Range Check", "config must be an object"
            )
        ground_truth = config.get("ground_truth", {})
        ranges = config.get("ranges", {})

        configuration_error = _validate_ground_truth(ground_truth)
        if configuration_error is None:
            assert isinstance(ground_truth, dict)
            configuration_error = _validate_ranges(ground_truth, ranges)
        if configuration_error is not None:
            return configuration_error_result(
                agent_answer, "Numeric Range Check", configuration_error
            )
        if not isinstance(agent_answer, dict):
            return _invalid_agent_answer(
                agent_answer, "Numeric Range Check", "agent answer must be an object"
            )

        assert isinstance(ground_truth, dict)
        assert isinstance(ranges, dict)

        metrics: dict[str, Any] = {}
        all_pass = True
        failures: list[str] = []

        for field, expected_value in ground_truth.items():
            range_config = ranges[field]
            minimum = float(range_config["min"])
            maximum = float(range_config["max"])
            metrics[f"{field}_expected"] = expected_value
            metrics[f"{field}_min"] = minimum
            metrics[f"{field}_max"] = maximum

            actual_value, found = get_nested_value(agent_answer, field)
            if not found:
                all_pass = False
                failures.append(f"Missing field: {field}")
                metrics[f"{field}_actual"] = None
                metrics[f"{field}_pass"] = False
                continue

            if isinstance(actual_value, str):
                try:
                    actual_value = float(actual_value)
                except (OverflowError, ValueError):
                    all_pass = False
                    failures.append(f"{field}: cannot parse '{actual_value}' as number")
                    metrics[f"{field}_actual"] = actual_value
                    metrics[f"{field}_pass"] = False
                    continue

            if actual_value is None or not is_finite_number(actual_value):
                all_pass = False
                failures.append(f"{field}: expected a finite numeric value")
                metrics[f"{field}_actual"] = actual_value
                metrics[f"{field}_pass"] = False
                continue

            actual_f = float(actual_value)
            within_range = minimum < actual_f < maximum
            metrics[f"{field}_actual"] = actual_value
            metrics[f"{field}_pass"] = within_range
            if not within_range:
                all_pass = False
                failures.append(
                    f"{field}: {actual_value} not in open interval ({minimum}, {maximum})"
                )

        lines = [f"Numeric Range Check: {'PASS' if all_pass else 'FAIL'}", ""]
        for field in ground_truth:
            check = "+" if metrics.get(f"{field}_pass") else "x"
            lines.append(
                f"  {check} {field}: {metrics.get(f'{field}_actual')} vs "
                f"{metrics.get(f'{field}_expected')} "
                f"(open interval: ({metrics.get(f'{field}_min')}, {metrics.get(f'{field}_max')}))"
            )
        if not all_pass and failures:
            lines.extend(["", "Failures:"])
            lines.extend(f"  - {failure}" for failure in failures)

        total_fields = len(ground_truth)
        fields_passed = sum(1 for field in ground_truth if metrics.get(f"{field}_pass", False))
        score = fields_passed / total_fields if total_fields > 0 else 0.0
        field_scores = {
            field: float(bool(metrics.get(f"{field}_pass", False))) for field in ground_truth
        }
        return GraderResult(
            passed=all_pass,
            metrics=_json_safe_metrics(metrics),
            reasoning="\n".join(lines),
            agent_answer=agent_answer,
            score=score,
            field_scores=field_scores,
        )
