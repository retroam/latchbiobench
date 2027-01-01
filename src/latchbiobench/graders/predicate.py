"""Predicate AST evaluator and restricted JSONPath resolver.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

import math
import re
from typing import Any

from latchbiobench.graders.base import MISSING, BinaryGrader, GraderResult
from latchbiobench.graders.number_contract import is_finite_number

BOOLEAN_OPS: set[str] = {
    "equals",
    "in",
    "unordered_set_eq",
    "and",
    "or",
    "not",
    "any",
    "every",
    "none",
    "field",
    "jaccard_ge",
}

SCALAR_OPS: set[str] = {
    "f1",
    "jaccard",
    "weighted_label",
}

KNOWN_OPS: set[str] = BOOLEAN_OPS | SCALAR_OPS

_JSONPATH_TOKEN_RE = re.compile(r"\.([A-Za-z_][A-Za-z_0-9]*)|\[\*\]")


def is_scalar_op(op: object) -> bool:
    """Return whether ``op`` produces a numeric score rather than a boolean."""
    return isinstance(op, str) and op in SCALAR_OPS


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not is_finite_number(value):
        return None
    return float(value)


def _require_finite_float(value: Any) -> float:
    result = _finite_float(value)
    if result is None:
        raise ValueError("expected a finite number")
    return result


def predicate_score_max(predicate: Any) -> float:
    """Return the largest positive raw score a predicate can emit."""
    if not isinstance(predicate, dict) or predicate.get("op") != "weighted_label":
        return 1.0
    raw_scores: list[object] = []
    table = predicate.get("table")
    if isinstance(table, dict):
        raw_scores.extend(table.values())
    raw_scores.append(predicate.get("default", 0))
    scores = [s for raw in raw_scores if (s := _finite_float(raw)) is not None and s > 0.0]
    return max(scores, default=0.0)


def resolve_jsonpath(value: Any, path: str, *, strict_containers: bool = False) -> list[Any]:
    """Resolve a restricted JSONPath (``$.a.b[*].c``) against ``value``."""
    if not isinstance(path, str) or not path.startswith("$"):
        raise ValueError(f"jsonpath must start with '$', got {path!r}")
    rest = path[1:]
    current: list[Any] = [value]
    pos = 0
    while pos < len(rest):
        match = _JSONPATH_TOKEN_RE.match(rest, pos)
        if match is None:
            raise ValueError(f"unsupported jsonpath token in {path!r} at offset {pos + 1}")
        if match.group(1) is not None:
            name = match.group(1)
            next_items: list[Any] = []
            for v in current:
                if not isinstance(v, dict):
                    if strict_containers:
                        raise ValueError(
                            f"expected object for {path!r} at '.{name}', got {type(v).__name__}"
                        )
                    continue
                if name in v:
                    next_items.append(v[name])
            current = next_items
        else:
            flattened: list[Any] = []
            for v in current:
                if isinstance(v, list):
                    flattened.extend(v)
                elif strict_containers:
                    raise ValueError(f"expected list for {path!r}, got {type(v).__name__}")
            current = flattened
        pos = match.end()
    return current


def resolve_answer_field(agent_answer: Any, answer_field: str) -> Any:
    """Bind a plain key or JSONPath ``answer_field`` against ``agent_answer``."""
    if answer_field.startswith("$"):
        matches = resolve_jsonpath(agent_answer, answer_field)
        if "[*]" in answer_field:
            return matches or MISSING
        return matches[0] if matches else MISSING
    if isinstance(agent_answer, dict) and answer_field in agent_answer:
        return agent_answer[answer_field]
    return MISSING


def _f1(predicted: set[Any], expected: set[Any]) -> float:
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    tp = len(predicted & expected)
    if tp == 0:
        return 0.0
    precision = tp / len(predicted)
    recall = tp / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _as_set(value: Any) -> set[Any]:
    if isinstance(value, set):
        return value
    if isinstance(value, (list, tuple)):
        return set(value)
    if isinstance(value, str):
        return {value}
    raise ValueError(f"expected list/tuple/set/str for set-valued op, got {type(value).__name__}")


def _max_jaccard(value: set[Any], possible_sets: list[Any]) -> float:
    if not possible_sets:
        return 0.0
    return max(_jaccard(value, _as_set(candidate)) for candidate in possible_sets)


def _as_comparable_number(actual: str) -> float | None:
    try:
        numeric = float(actual.strip())
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _values_equal(actual: Any, expected: Any, *, case_insensitive_str: bool = False) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual is expected
    if isinstance(actual, float) and math.isnan(actual):
        return False
    if isinstance(expected, float) and math.isnan(expected):
        return False
    if isinstance(expected, (int, float)) and isinstance(actual, str):
        numeric_actual = _as_comparable_number(actual)
        return numeric_actual is not None and numeric_actual == expected
    if case_insensitive_str and isinstance(actual, str) and isinstance(expected, str):
        return actual.strip().casefold() == expected.strip().casefold()
    return bool(actual == expected)


def predicate_configuration_error(
    predicate: Any, *, path: str = "predicate", depth: int = 0
) -> str | None:
    """Validate predicate AST statically without inspecting an agent answer."""
    if depth > 16:
        return f"{path} exceeds maximum nesting depth 16"
    if not isinstance(predicate, dict):
        return f"{path} must be an object"
    op = predicate.get("op")
    if not isinstance(op, str) or op not in KNOWN_OPS:
        return f"{path}.op must be one of {sorted(KNOWN_OPS)}, got {op!r}"
    if depth > 0 and is_scalar_op(op):
        return f"{path}.op {op!r} is scalar and cannot be nested under a boolean op"

    if op == "equals":
        return None if "arg" in predicate else f"{path} requires 'arg'"
    if op == "in":
        args = predicate.get("args")
        return None if isinstance(args, list) and args else f"{path}.args must be non-empty"
    if op == "unordered_set_eq":
        return (
            None
            if isinstance(predicate.get("expected"), list)
            else f"{path}.expected must be a list"
        )
    if op in {"and", "or"}:
        args = predicate.get("args")
        if not isinstance(args, list) or not args:
            return f"{path}.args must be a non-empty list"
        for i, child in enumerate(args):
            err = predicate_configuration_error(child, path=f"{path}.args[{i}]", depth=depth + 1)
            if err is not None:
                return err
        return None
    if op == "not":
        if "arg" not in predicate:
            return f"{path} requires 'arg'"
        return predicate_configuration_error(predicate["arg"], path=f"{path}.arg", depth=depth + 1)
    if op in {"any", "every", "none"}:
        jsonpath = predicate.get("path")
        if not isinstance(jsonpath, str):
            return f"{path}.path must be a string"
        try:
            resolve_jsonpath({}, jsonpath)
        except ValueError as exc:
            return f"{path}.path is invalid: {exc}"
        if "body" not in predicate:
            return f"{path} requires 'body'"
        return predicate_configuration_error(
            predicate["body"], path=f"{path}.body", depth=depth + 1
        )
    if op == "field":
        name = predicate.get("name")
        if not isinstance(name, str) or not name:
            return f"{path}.name must be a non-empty string"
        if "body" not in predicate:
            return f"{path} requires 'body'"
        return predicate_configuration_error(
            predicate["body"], path=f"{path}.body", depth=depth + 1
        )
    if op in {"jaccard_ge", "jaccard"}:
        possible = predicate.get("possible_sets")
        if not isinstance(possible, list) or not possible:
            return f"{path}.possible_sets must be a non-empty list"
        if op == "jaccard_ge":
            thr = _finite_float(predicate.get("threshold"))
            if thr is None or not 0.0 <= thr <= 1.0:
                return f"{path}.threshold must be in [0, 1]"
        return None
    if op == "f1":
        return (
            None
            if isinstance(predicate.get("expected"), list)
            else f"{path}.expected must be a list"
        )
    if op == "weighted_label":
        table = predicate.get("table")
        if not isinstance(table, dict):
            return f"{path}.table must be an object"
        for label, raw_score in table.items():
            if not is_finite_number(raw_score):
                return f"{path}.table[{label!r}] must be a finite number"
        if not is_finite_number(predicate.get("default", 0)):
            return f"{path}.default must be a finite number"
        return None
    return f"{path}.op is unsupported: {op!r}"


def threshold_configuration_error(
    predicate: Any, threshold: Any, *, path: str = "threshold"
) -> str | None:
    """Validate ``threshold`` for scalar predicate ops."""
    op = predicate.get("op") if isinstance(predicate, dict) else None
    if not is_scalar_op(op):
        return None
    normalized = _finite_float(threshold)
    if normalized is None or normalized < 0.0:
        return f"{path} must be a finite non-negative number for scalar predicates"
    if op in {"f1", "jaccard"} and normalized > 1.0:
        return f"{path} must be in [0, 1] for {op}"
    return None


def binary_score_applies(role: Any, is_scalar: bool, binary_score: Any) -> bool:
    """Return whether ``binary_score`` binarizes a scalar leaf."""
    return binary_score is True and is_scalar and role in {"gate", "additive"}


def evaluate_predicate(
    pred: Any, value: Any, *, case_insensitive_str: bool = False
) -> bool | float:
    """Evaluate a predicate AST node against ``value``."""
    if not isinstance(pred, dict) or "op" not in pred:
        raise ValueError(f"predicate must be a dict with 'op', got {pred!r}")
    op = pred["op"]

    if op == "equals":
        return _values_equal(value, pred["arg"], case_insensitive_str=case_insensitive_str)
    if op == "in":
        return any(
            _values_equal(value, candidate, case_insensitive_str=case_insensitive_str)
            for candidate in pred["args"]
        )
    if op == "unordered_set_eq":
        return _as_set(value) == _as_set(pred["expected"])
    if op == "and":
        return all(
            evaluate_predicate(p, value, case_insensitive_str=case_insensitive_str)
            for p in pred["args"]
        )
    if op == "or":
        return any(
            evaluate_predicate(p, value, case_insensitive_str=case_insensitive_str)
            for p in pred["args"]
        )
    if op == "not":
        return not evaluate_predicate(pred["arg"], value, case_insensitive_str=case_insensitive_str)
    if op == "any":
        matches = resolve_jsonpath(value, pred["path"], strict_containers=True)
        return any(
            evaluate_predicate(pred["body"], v, case_insensitive_str=case_insensitive_str)
            for v in matches
        )
    if op == "every":
        matches = resolve_jsonpath(value, pred["path"], strict_containers=True)
        return len(matches) > 0 and all(
            evaluate_predicate(pred["body"], v, case_insensitive_str=case_insensitive_str)
            for v in matches
        )
    if op == "none":
        matches = resolve_jsonpath(value, pred["path"], strict_containers=True)
        return len(matches) > 0 and not any(
            evaluate_predicate(pred["body"], v, case_insensitive_str=case_insensitive_str)
            for v in matches
        )
    if op == "field":
        name = pred["name"]
        if not isinstance(value, dict) or name not in value:
            return False
        return evaluate_predicate(
            pred["body"], value[name], case_insensitive_str=case_insensitive_str
        )
    if op == "jaccard_ge":
        return _max_jaccard(_as_set(value), pred["possible_sets"]) >= float(pred["threshold"])
    if op == "f1":
        return _f1(_as_set(value), _as_set(pred["expected"]))
    if op == "jaccard":
        return _max_jaccard(_as_set(value), pred["possible_sets"])
    if op == "weighted_label":
        return _require_finite_float(pred["table"].get(value, pred.get("default", 0)))

    raise ValueError(f"unknown predicate op: {op!r}")


def apply_role(
    role: Any,
    raw: Any,
    is_scalar: bool,
    threshold: float,
    *,
    binary_score: bool = False,
    score_max: float = 1.0,
) -> tuple[str, bool, float]:
    """Map ``(role, raw_verdict)`` to ``(kind, passed, score)``."""
    if role == "hard_fail":
        scalar = _require_finite_float(raw) if is_scalar else 0.0
        triggered = scalar >= threshold if is_scalar else bool(raw)
        return "hard_fail", not triggered, 0.0 if triggered else 1.0
    if role in {"additive", "gate"}:
        if not is_scalar:
            passed = bool(raw)
            return "scoring", passed, 1.0 if passed else 0.0
        score = _require_finite_float(raw)
        if binary_score:
            passed = score >= threshold
            return "scoring", passed, score_max if passed else 0.0
        if role == "additive":
            passed = score > 0.0 and score >= threshold
            return "scoring", passed, score
        return "scoring", score >= threshold, score
    return "scoring", False, 0.0


class PredicateLeafGrader(BinaryGrader):
    """Evaluate a root-level predicate leaf (``gate`` or ``hard_fail``)."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        if not isinstance(config, dict):
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "predicate_leaf config must be an object"},
                reasoning="predicate_leaf: config must be an object",
                agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
                score=0.0,
            )

        predicate = config.get("predicate")
        role = config.get("role")
        answer_field = config.get("answer_field")
        raw_threshold = config.get("threshold", 1.0)
        binary_score = config.get("binary_score", False)
        name = config.get("name") or "predicate_leaf"
        score_max = 1.0 if role == "hard_fail" else predicate_score_max(predicate)

        err = predicate_configuration_error(predicate) or threshold_configuration_error(
            predicate, raw_threshold
        )
        if err is not None:
            return GraderResult(
                passed=False,
                metrics={"configuration_error": err},
                reasoning=f"{name}: CONFIGURATION ERROR: {err}",
                agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
                score=0.0,
                score_max=score_max,
            )
        if role not in ("gate", "hard_fail"):
            return GraderResult(
                passed=False,
                metrics={"configuration_error": f"invalid root role {role!r}"},
                reasoning=f"{name}: CONFIGURATION ERROR: invalid root role {role!r}",
                agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
                score=0.0,
                score_max=score_max,
            )
        if not isinstance(agent_answer, dict):
            return GraderResult(
                passed=False,
                metrics={"invalid_answer": "agent answer must be an object"},
                reasoning=f"{name}: FAIL (agent answer must be an object)",
                agent_answer=None,
                score=0.0,
                score_max=score_max,
            )

        op = predicate.get("op") if isinstance(predicate, dict) else None
        scalar = is_scalar_op(op)
        threshold = float(raw_threshold) if scalar else 1.0

        value: Any
        if answer_field is None:
            value = agent_answer
        elif isinstance(answer_field, str) and answer_field:
            try:
                value = resolve_answer_field(agent_answer, answer_field)
            except ValueError as exc:
                return GraderResult(
                    passed=False,
                    metrics={"configuration_error": str(exc)},
                    reasoning=f"{name}: invalid answer_field: {exc}",
                    agent_answer=agent_answer,
                    score=0.0,
                    score_max=score_max,
                )
        else:
            value = MISSING

        if value is MISSING:
            return GraderResult(
                passed=False,
                metrics={"missing_answer_field": True, "role": role},
                reasoning=f"{name}: FAIL (missing answer field {answer_field!r})",
                agent_answer=agent_answer,
                score=0.0,
                score_max=score_max,
            )

        try:
            raw = evaluate_predicate(predicate, value, case_insensitive_str=(role == "hard_fail"))
        except (ValueError, KeyError, TypeError) as exc:
            return GraderResult(
                passed=False,
                metrics={"invalid_answer": str(exc)},
                reasoning=f"{name}: FAIL ({exc})",
                agent_answer=agent_answer,
                score=0.0,
                score_max=score_max,
            )

        binarized = binary_score_applies(role, scalar, binary_score)
        _, passed, score = apply_role(
            role,
            raw,
            scalar,
            threshold,
            binary_score=binarized,
            score_max=score_max,
        )
        return GraderResult(
            passed=passed,
            metrics={"op": op, "role": role, "raw": raw},
            reasoning=f"{name}: {'PASS' if passed else 'FAIL'} (raw={raw!r})",
            agent_answer=agent_answer,
            score=score,
            field_scores={str(name): score},
            score_max=score_max,
        )
