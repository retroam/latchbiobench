"""Composite graders: all_of, average_of, any_of, dict_match, list_match.

Supports both synchronous deterministic evaluation and asynchronous evaluation
when any nested child is an LLM-judged ``rubric`` grader (e.g., DietBench).

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

import math
from typing import Any

from inspect_ai.model import Model

from latchbiobench.graders.base import (
    MISSING,
    BinaryGrader,
    GraderResult,
    normalize_score,
)
from latchbiobench.graders.number_contract import is_finite_number
from latchbiobench.graders.predicate import (
    apply_role,
    binary_score_applies,
    evaluate_predicate,
    is_scalar_op,
    predicate_configuration_error,
    predicate_score_max,
    resolve_answer_field,
    threshold_configuration_error,
)
from latchbiobench.graders.rubric import evaluate_rubric


def _is_leaf(node: Any) -> bool:
    return isinstance(node, dict) and "predicate" in node and "type" not in node


def _child_label(child: Any, index: int) -> str:
    if not isinstance(child, dict):
        return f"children[{index}]"
    if _is_leaf(child):
        return str(child.get("name") or f"children[{index}]")
    child_type = child.get("type")
    child_config = child.get("config")
    if child_type == "predicate_leaf" and isinstance(child_config, dict):
        return str(child_config.get("name") or f"children[{index}].predicate_leaf")
    return str(child.get("name") or f"children[{index}].{child_type or 'unknown'}")


def _child_points(child: Any) -> tuple[float | None, str | None]:
    if not isinstance(child, dict) or "points" not in child:
        return None, None
    points = child["points"]
    if isinstance(points, bool) or not is_finite_number(points) or float(points) <= 0.0:
        return None, "child 'points' must be a finite number greater than zero"
    if child.get("role") == "hard_fail" or (
        isinstance(child.get("config"), dict) and child["config"].get("role") == "hard_fail"
    ):
        return None, "'points' is invalid on a hard_fail child"
    return float(points), None


def _bind_field(value: Any, field: Any) -> Any:
    if field is None:
        return value
    if isinstance(field, str) and field.startswith("$"):
        try:
            return resolve_answer_field(value, field)
        except ValueError:
            return MISSING
    if isinstance(value, dict) and isinstance(field, str):
        return value.get(field, MISSING)
    return MISSING


def _evaluate_leaf(
    leaf: dict[str, Any], value: Any
) -> tuple[str, bool, float, float, str, dict[str, Any]]:
    role = leaf.get("role")
    predicate = leaf.get("predicate")
    raw_threshold = leaf.get("threshold", 1.0)
    binary_score = leaf.get("binary_score", False)
    op = predicate.get("op") if isinstance(predicate, dict) else None
    scalar = is_scalar_op(op)
    kind = "hard_fail" if role == "hard_fail" else "scoring"
    score_max = 0.0 if role == "hard_fail" else predicate_score_max(predicate)
    label = str(leaf.get("name") or (f"{op}-leaf" if op else "(unnamed)"))

    if role not in {"gate", "additive", "hard_fail"}:
        return (
            kind,
            False,
            0.0,
            score_max,
            label,
            {"configuration_error": f"unknown predicate role {role!r}"},
        )
    err = predicate_configuration_error(predicate) or threshold_configuration_error(
        predicate, raw_threshold
    )
    if err is not None:
        return kind, False, 0.0, score_max, label, {"configuration_error": err}
    threshold = float(raw_threshold) if scalar else 1.0

    if value is MISSING:
        return (
            kind,
            False,
            0.0,
            score_max,
            label,
            {
                "op": op,
                "role": role,
                "missing_answer_field": True,
            },
        )

    try:
        raw = evaluate_predicate(predicate, value, case_insensitive_str=(role == "hard_fail"))
    except (KeyError, TypeError, ValueError) as exc:
        return (
            kind,
            False,
            0.0,
            score_max,
            label,
            {
                "invalid_answer": str(exc),
                "role": role,
                "op": op,
            },
        )

    binarized = binary_score_applies(role, scalar, binary_score)
    kind, passed, score = apply_role(
        role, raw, scalar, threshold, binary_score=binarized, score_max=score_max
    )
    return (
        kind,
        passed,
        score,
        score_max,
        label,
        {
            "op": op,
            "role": role,
            "raw": raw,
        },
    )


def evaluate_composite_predicate_leaf(
    agent_answer: dict[str, Any], config: dict[str, Any]
) -> GraderResult:
    """Evaluate a predicate leaf with composite roles (including ``additive``)."""
    value = _bind_field(agent_answer, config.get("answer_field"))
    kind, passed, score, score_max, label, info = _evaluate_leaf(config, value)
    return GraderResult(
        passed=passed,
        metrics={"kind": kind, "name": label, **info},
        reasoning=f"Composite predicate leaf {label!r}: {'PASS' if passed else 'FAIL'}",
        agent_answer=agent_answer,
        score=score,
        field_scores={label: score},
        score_max=score_max,
    )


def _classify_child(child: Any, *, allow_additive: bool) -> tuple[str, str | None]:
    if not isinstance(child, dict):
        return "invalid", "composite child must be an object"
    allowed_roles = {"gate", "additive"} if allow_additive else {"gate"}
    if _is_leaf(child):
        role = child.get("role")
        if role in allowed_roles:
            return "scoring", None
        if role == "hard_fail":
            return "hard_fail", None
        return "invalid", f"invalid leaf role {role!r}"
    child_type = child.get("type")
    child_config = child.get("config")
    if not isinstance(child_type, str) or not isinstance(child_config, dict):
        return "invalid", "typed child must have string 'type' and dict 'config'"
    if child_type == "predicate_leaf":
        role = child_config.get("role")
        if role in allowed_roles:
            return "scoring", None
        if role == "hard_fail":
            return "hard_fail", None
        return "invalid", f"invalid predicate_leaf role {role!r}"
    return "scoring", None


def _eval_child_sync(
    child: Any, agent_answer: dict[str, Any], index: int, *, allow_additive: bool
) -> tuple[str, bool, float, float, str, dict[str, Any]]:
    from latchbiobench.graders import get_grader

    kind, role_err = _classify_child(child, allow_additive=allow_additive)
    label = _child_label(child, index)
    if role_err is not None:
        return "invalid", False, 0.0, 1.0, label, {"configuration_error": role_err}
    if _is_leaf(child):
        res = evaluate_composite_predicate_leaf(agent_answer, child)
        return kind, res.passed, res.score, res.score_max, label, res.metrics
    child_type = child["type"]
    child_config = child["config"]
    if child_type == "predicate_leaf":
        res = evaluate_composite_predicate_leaf(agent_answer, child_config)
        return kind, res.passed, res.score, res.score_max, label, res.metrics
    try:
        grader = get_grader(child_type)
    except ValueError as exc:
        return "invalid", False, 0.0, 1.0, label, {"configuration_error": str(exc)}
    res = grader.evaluate_answer(agent_answer, child_config)
    return (
        kind,
        res.passed,
        res.score,
        res.score_max,
        label,
        {
            "sub_metrics": res.metrics,
            "sub_reasoning": res.reasoning,
        },
    )


async def _eval_child_async(
    child: Any,
    agent_answer: dict[str, Any],
    index: int,
    *,
    allow_additive: bool,
    judge_model: Model | None = None,
) -> tuple[str, bool, float, float, str, dict[str, Any]]:
    kind, role_err = _classify_child(child, allow_additive=allow_additive)
    label = _child_label(child, index)
    if role_err is not None:
        return "invalid", False, 0.0, 1.0, label, {"configuration_error": role_err}
    if not _is_leaf(child):
        child_type = child["type"]
        child_config = child["config"]
        if child_type == "rubric":
            res = await evaluate_rubric(agent_answer, child_config, judge_model=judge_model)
            return (
                kind,
                res.passed,
                res.score,
                res.score_max,
                label,
                {
                    "sub_metrics": res.metrics,
                    "sub_reasoning": res.reasoning,
                },
            )
        if child_type in ("all_of", "composite"):
            res = await AllOfGrader().evaluate_answer_async(
                agent_answer, child_config, judge_model=judge_model
            )
            return (
                kind,
                res.passed,
                res.score,
                res.score_max,
                label,
                {
                    "sub_metrics": res.metrics,
                    "sub_reasoning": res.reasoning,
                },
            )
        if child_type == "average_of":
            res = await AverageOfGrader().evaluate_answer_async(
                agent_answer, child_config, judge_model=judge_model
            )
            return (
                kind,
                res.passed,
                res.score,
                res.score_max,
                label,
                {
                    "sub_metrics": res.metrics,
                    "sub_reasoning": res.reasoning,
                },
            )
        if child_type == "any_of":
            res = await AnyOfGrader().evaluate_answer_async(
                agent_answer, child_config, judge_model=judge_model
            )
            return (
                kind,
                res.passed,
                res.score,
                res.score_max,
                label,
                {
                    "sub_metrics": res.metrics,
                    "sub_reasoning": res.reasoning,
                },
            )
    return _eval_child_sync(child, agent_answer, index, allow_additive=allow_additive)


def _check_disjoint_fields(
    agent_answer: dict[str, Any], disjoint_fields: object
) -> tuple[list[dict[str, Any]], str | None]:
    """Validate optional ``disjoint_fields`` groups (lists that must not overlap)."""
    if disjoint_fields is None:
        return [], None
    if not isinstance(disjoint_fields, list):
        return [], "disjoint_fields must be a list of field-name lists"
    violations: list[dict[str, Any]] = []
    for idx, group in enumerate(disjoint_fields):
        if (
            not isinstance(group, list)
            or len(group) < 2
            or any(not isinstance(f, str) or not f.strip() for f in group)
        ):
            return [], f"disjoint_fields[{idx}] must be a list of at least two field names"
        seen: dict[str, str] = {}
        overlaps: dict[str, list[str]] = {}
        for field in group:
            raw_val = _bind_field(agent_answer, field)
            if not isinstance(raw_val, list):
                continue
            for item in raw_val:
                key = str(item).strip().upper()
                if not key:
                    continue
                if key in seen and seen[key] != field:
                    overlaps.setdefault(key, [seen[key]])
                    if field not in overlaps[key]:
                        overlaps[key].append(field)
                else:
                    seen[key] = field
        if overlaps:
            violations.append(
                {
                    "fields": list(group),
                    "overlapping_items": sorted(overlaps.keys()),
                }
            )
    return violations, None


def _children_metrics_map(
    entries: list[tuple[bool, float, float, str, dict[str, Any]]],
    hard_fails: list[tuple[bool, str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Preserve nested child metrics (including rubric criterion verdicts) for auditing."""
    out: dict[str, dict[str, Any]] = {}
    for p, sc, sm, label, info in entries:
        out[label] = {"passed": p, "score": sc, "score_max": sm, **info}
    for p, label, info in hard_fails:
        out[f"hard_fail:{label}"] = {"passed": p, **info}
    return out


def _aggregate_all_of(
    agent_answer: dict[str, Any],
    evaluated: list[tuple[str, bool, float, float, str, dict[str, Any]]],
    config: dict[str, Any] | None = None,
) -> GraderResult:
    required: list[tuple[bool, float, float, str, dict[str, Any]]] = []
    hard_fails: list[tuple[bool, str, dict[str, Any]]] = []
    misconfigured: list[str] = []

    for kind, passed, score, score_max, label, info in evaluated:
        if kind == "invalid" or info.get("configuration_error") is not None:
            misconfigured.append(label)
        elif kind == "hard_fail":
            hard_fails.append((passed, label, info))
        else:
            required.append((passed, score, score_max, label, info))

    disjoint_violations, disjoint_err = _check_disjoint_fields(
        agent_answer, (config or {}).get("disjoint_fields")
    )
    if disjoint_err is not None:
        misconfigured.append(f"disjoint_fields: {disjoint_err}")

    failed = [label for p, _, _, label, _ in required if not p]
    hf_triggered = [label for p, label, _ in hard_fails if not p]
    passed = (
        len(required) > 0
        and not failed
        and not hf_triggered
        and not misconfigured
        and not disjoint_violations
    )
    lines = [f"all_of: {'PASS' if passed else 'FAIL'}"]
    for p, sc, _, label, _ in required:
        lines.append(f"  {'+' if p else 'x'} {label} (score={sc:.3f})")
    for p, label, _ in hard_fails:
        lines.append(
            f"  {'+' if p else 'x'} hard_fail {label}: {'not triggered' if p else 'TRIGGERED'}"
        )
    for viol in disjoint_violations:
        lines.append(
            f"  x disjoint_fields {viol['fields']}: overlapping items {viol['overlapping_items']}"
        )
    return GraderResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        metrics={
            "type": "all_of",
            "scoring_count": len(required),
            "scoring_passed": sum(1 for p, *_ in required if p),
            "failed_children": failed,
            "hard_fail_triggered": hf_triggered,
            "children_metrics": _children_metrics_map(required, hard_fails),
            **({"disjoint_violations": disjoint_violations} if disjoint_violations else {}),
            **({"misconfigured_children": misconfigured} if misconfigured else {}),
        },
        reasoning="\n".join(lines),
        agent_answer=agent_answer,
        field_scores={label: sc for _, sc, _, label, _ in required},
    )


def _aggregate_average_of(
    agent_answer: dict[str, Any],
    config: dict[str, Any],
    children: list[Any],
    evaluated: list[tuple[str, bool, float, float, str, dict[str, Any]]],
) -> GraderResult:
    scoring: list[tuple[bool, float, float, str, dict[str, Any]]] = []
    hard_fails: list[tuple[bool, str, dict[str, Any]]] = []
    misconfigured: list[str] = []

    for child, (kind, passed, score, score_max, label, info) in zip(
        children, evaluated, strict=True
    ):
        points, pts_err = _child_points(child)
        if pts_err is not None:
            misconfigured.append(label)
            continue
        if kind == "invalid" or info.get("configuration_error") is not None:
            misconfigured.append(label)
            continue
        if kind == "hard_fail":
            hard_fails.append((passed, label, info))
            continue
        scaled_score = score
        scaled_max = score_max
        if points is not None and score_max > 0.0:
            scaled_score = points * normalize_score(score, score_max)
            scaled_max = points
        effective_passed = passed and not (info.get("role") == "additive" and score <= 0.0)
        scoring.append((effective_passed, scaled_score, scaled_max, label, info))

    total_score = sum(s for _, s, *_ in scoring)
    denom = sum(sm for _, _, sm, *_ in scoring)
    scoring_count = len(scoring)
    scoring_passed = sum(1 for p, *_ in scoring if p)
    hf_triggered = [label for p, label, _ in hard_fails if not p]

    pass_rule = str(config.get("pass_rule", "all"))
    pass_rule_error: str | None = None
    if pass_rule == "all":
        scoring_ok = scoring_passed == scoring_count
    elif pass_rule == "min_passing":
        minimum = config.get("min_passing_children", scoring_count)
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum <= 0:
            pass_rule_error = f"invalid min_passing_children {minimum!r}"
            scoring_ok = False
        else:
            scoring_ok = scoring_passed >= minimum
    elif pass_rule == "score_threshold":
        if "score_threshold" not in config:
            pass_rule_error = "score_threshold pass_rule requires score_threshold"
            scoring_ok = False
        else:
            thr = config["score_threshold"]
            if not is_finite_number(thr) or float(thr) < 0.0:
                pass_rule_error = "invalid score_threshold"
                scoring_ok = False
            else:
                scoring_ok = total_score >= float(thr)
    else:
        pass_rule_error = f"unknown pass_rule {pass_rule!r}"
        scoring_ok = False

    blocked = (
        bool(hf_triggered)
        or bool(misconfigured)
        or pass_rule_error is not None
        or scoring_count == 0
        or not math.isfinite(denom)
        or denom <= 0.0
    )
    norm_score = 0.0 if blocked else normalize_score(total_score, denom)
    passed = scoring_ok and not blocked

    lines = [
        (
            f"average_of [pass_rule={pass_rule}]: {'PASS' if passed else 'FAIL'} "
            f"(normalized={norm_score:.3f}, raw={total_score:.3f}/{denom:.3f})"
        )
    ]
    for p, sc, sm, label, _ in scoring:
        lines.append(f"  {'+' if p else 'x'} {label} ({sc:.3f}/{sm:.3f})")
    for p, label, _ in hard_fails:
        lines.append(
            f"  {'+' if p else 'x'} hard_fail {label}: {'not triggered' if p else 'TRIGGERED'}"
        )
    return GraderResult(
        passed=passed,
        score=norm_score,
        metrics={
            "type": "average_of",
            "pass_rule": pass_rule,
            "scoring_count": scoring_count,
            "scoring_passed": scoring_passed,
            "scoring_total_score": total_score,
            "score_denominator": denom,
            "hard_fail_triggered": hf_triggered,
            "children_metrics": _children_metrics_map(scoring, hard_fails),
            **({"misconfigured_children": misconfigured} if misconfigured else {}),
            **({"configuration_error": pass_rule_error} if pass_rule_error else {}),
        },
        reasoning="\n".join(lines),
        agent_answer=agent_answer,
        field_scores={label: sc for _, sc, _, label, _ in scoring},
    )


class AllOfGrader(BinaryGrader):
    """Strict conjunction: every required child must pass and no hard_fail may trigger."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        children = config.get("children")
        if not isinstance(children, list):
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "all_of missing children list"},
                reasoning="all_of: missing children list",
                agent_answer=agent_answer,
                score=0.0,
            )
        evaluated = [
            _eval_child_sync(child, agent_answer, i, allow_additive=False)
            for i, child in enumerate(children)
        ]
        return _aggregate_all_of(agent_answer, evaluated, config)

    async def evaluate_answer_async(
        self,
        agent_answer: dict[str, Any],
        config: dict[str, Any],
        *,
        judge_model: Model | None = None,
    ) -> GraderResult:
        children = config.get("children")
        if not isinstance(children, list):
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "all_of missing children list"},
                reasoning="all_of: missing children list",
                agent_answer=agent_answer,
                score=0.0,
            )
        evaluated = [
            await _eval_child_async(
                child,
                agent_answer,
                i,
                allow_additive=False,
                judge_model=judge_model,
            )
            for i, child in enumerate(children)
        ]
        return _aggregate_all_of(agent_answer, evaluated, config)


class AverageOfGrader(BinaryGrader):
    """Normalized partial-credit aggregator supporting optional ``points`` and ``pass_rule``."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        children = config.get("children")
        if not isinstance(children, list):
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "average_of missing children list"},
                reasoning="average_of: missing children list",
                agent_answer=agent_answer,
                score=0.0,
            )
        evaluated = [
            _eval_child_sync(child, agent_answer, i, allow_additive=True)
            for i, child in enumerate(children)
        ]
        return _aggregate_average_of(agent_answer, config, children, evaluated)

    async def evaluate_answer_async(
        self,
        agent_answer: dict[str, Any],
        config: dict[str, Any],
        *,
        judge_model: Model | None = None,
    ) -> GraderResult:
        children = config.get("children")
        if not isinstance(children, list):
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "average_of missing children list"},
                reasoning="average_of: missing children list",
                agent_answer=agent_answer,
                score=0.0,
            )
        evaluated = [
            await _eval_child_async(
                child,
                agent_answer,
                i,
                allow_additive=True,
                judge_model=judge_model,
            )
            for i, child in enumerate(children)
        ]
        return _aggregate_average_of(agent_answer, config, children, evaluated)


def _aggregate_any_of(
    agent_answer: dict[str, Any],
    evaluated: list[tuple[str, bool, float, float, str, dict[str, Any]]],
) -> GraderResult:
    scoring: list[tuple[bool, float, float, str, dict[str, Any]]] = []
    hard_fails: list[tuple[bool, str, dict[str, Any]]] = []
    misconfigured: list[str] = []

    for kind, passed, score, score_max, label, info in evaluated:
        if kind == "invalid" or info.get("configuration_error") is not None:
            misconfigured.append(label)
        elif kind == "hard_fail":
            hard_fails.append((passed, label, info))
        else:
            effective_passed = passed and not (info.get("role") == "additive" and score <= 0.0)
            scoring.append((effective_passed, score, score_max, label, info))

    hf_triggered = [label for p, label, _ in hard_fails if not p]
    blocked = bool(hf_triggered) or bool(misconfigured) or len(scoring) == 0
    best_score = (
        0.0
        if blocked
        else max(
            (normalize_score(sc, sm) for _, sc, sm, _, _ in scoring),
            default=0.0,
        )
    )
    passed = (not blocked) and any(p for p, *_ in scoring)
    return GraderResult(
        passed=passed,
        score=best_score,
        metrics={
            "type": "any_of",
            "best_score": best_score,
            "scoring_count": len(scoring),
            "hard_fail_triggered": hf_triggered,
            "children_metrics": _children_metrics_map(scoring, hard_fails),
            **({"misconfigured_children": misconfigured} if misconfigured else {}),
        },
        reasoning=f"any_of: {'PASS' if passed else 'FAIL'} (best_score={best_score:.3f})",
        agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
    )


class AnyOfGrader(BinaryGrader):
    """Disjunction over alternative ground-truth children."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        children = config.get("children")
        if not isinstance(children, list) or not children:
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "any_of missing children list"},
                reasoning="any_of: missing children list",
                agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
                score=0.0,
            )
        results = [
            _eval_child_sync(child, agent_answer, i, allow_additive=True)
            for i, child in enumerate(children)
        ]
        return _aggregate_any_of(agent_answer, results)

    async def evaluate_answer_async(
        self,
        agent_answer: dict[str, Any],
        config: dict[str, Any],
        *,
        judge_model: Model | None = None,
    ) -> GraderResult:
        children = config.get("children")
        if not isinstance(children, list) or not children:
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "any_of missing children list"},
                reasoning="any_of: missing children list",
                agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
                score=0.0,
            )
        results = [
            await _eval_child_async(
                child,
                agent_answer,
                i,
                allow_additive=True,
                judge_model=judge_model,
            )
            for i, child in enumerate(children)
        ]
        return _aggregate_any_of(agent_answer, results)


def _dict_entry_score_max(gt_entry: Any) -> float:
    if not isinstance(gt_entry, dict):
        return 0.0
    if "predicate" in gt_entry:
        return (
            0.0
            if gt_entry.get("role") == "hard_fail"
            else predicate_score_max(gt_entry.get("predicate"))
        )
    fields = gt_entry.get("fields")
    if not isinstance(fields, dict):
        return 0.0
    return sum(
        0.0
        if not isinstance(leaf, dict) or leaf.get("role") == "hard_fail"
        else predicate_score_max(leaf.get("predicate"))
        for leaf in fields.values()
    )


class DictMatchGrader(BinaryGrader):
    """Key-by-key predicate matcher for structured dictionary answers."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        answer_field = config.get("answer_field")
        gt = config.get("ground_truth")
        per_entry_rule = str(config.get("per_entry_rule", "gates_all_pass"))
        if (
            not isinstance(answer_field, str)
            or not answer_field.strip()
            or not isinstance(gt, dict)
            or not gt
            or per_entry_rule not in {"gates_all_pass", "all_pass"}
        ):
            return GraderResult(
                passed=False,
                metrics={"configuration_error": "invalid dict_match config"},
                reasoning="dict_match: invalid config",
                agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
                score=0.0,
            )
        if not isinstance(agent_answer, dict):
            return GraderResult(
                passed=False,
                metrics={"error": "agent answer must be an object"},
                reasoning="dict_match: FAIL (agent answer must be an object)",
                agent_answer=None,
                score=0.0,
            )
        agent_dict = agent_answer.get(answer_field)
        if not isinstance(agent_dict, dict):
            return GraderResult(
                passed=False,
                metrics={"error": f"agent_answer.{answer_field!r} must be an object"},
                reasoning=f"dict_match: FAIL (agent_answer.{answer_field!r} is not a dict)",
                agent_answer=agent_answer,
                score=0.0,
            )

        all_pass = True
        raw_score = 0.0
        score_denom = 0.0
        field_scores: dict[str, float] = {}
        hard_fail_triggered: list[str] = []
        failing_keys: list[str] = []
        misconfigured: list[str] = []

        for gt_key, gt_entry in gt.items():
            score_denom += _dict_entry_score_max(gt_entry)
            if gt_key not in agent_dict:
                all_pass = False
                field_scores[str(gt_key)] = 0.0
                failing_keys.append(str(gt_key))
                continue
            agent_val = agent_dict[gt_key]
            if isinstance(gt_entry, dict) and "predicate" in gt_entry:
                kind, passed, sc, _, _, info = _evaluate_leaf(gt_entry, agent_val)
                field_scores[str(gt_key)] = sc
                if info.get("configuration_error") is not None:
                    misconfigured.append(str(gt_key))
                    all_pass = False
                    failing_keys.append(str(gt_key))
                elif kind == "hard_fail":
                    if not passed:
                        hard_fail_triggered.append(str(gt_key))
                        all_pass = False
                else:
                    raw_score += sc
                    if not passed:
                        all_pass = False
                        failing_keys.append(str(gt_key))
            elif isinstance(gt_entry, dict) and isinstance(gt_entry.get("fields"), dict):
                ok = True
                gate_ok = True
                for fname, leaf in gt_entry["fields"].items():
                    fval = agent_val.get(fname, MISSING) if isinstance(agent_val, dict) else MISSING
                    if not isinstance(leaf, dict):
                        misconfigured.append(f"{gt_key}.{fname}")
                        ok = False
                        gate_ok = False
                        field_scores[f"{gt_key}.{fname}"] = 0.0
                        continue
                    kind, passed, sc, _, _, info = _evaluate_leaf(leaf, fval)
                    field_scores[f"{gt_key}.{fname}"] = sc
                    role = leaf.get("role")
                    if info.get("configuration_error") is not None:
                        misconfigured.append(f"{gt_key}.{fname}")
                        ok = False
                        gate_ok = False
                    elif kind == "hard_fail":
                        if not passed:
                            hard_fail_triggered.append(f"{gt_key}.{fname}")
                            ok = False
                            gate_ok = False
                    else:
                        raw_score += sc
                        if not passed:
                            ok = False
                        if role == "gate" and not passed:
                            gate_ok = False
                entry_passed = gate_ok if per_entry_rule == "gates_all_pass" else ok
                if not entry_passed:
                    all_pass = False
                    failing_keys.append(str(gt_key))
            else:
                misconfigured.append(str(gt_key))
                all_pass = False
                failing_keys.append(str(gt_key))

        veto = bool(hard_fail_triggered) or bool(misconfigured)
        score = 0.0 if (veto or score_denom <= 0.0) else normalize_score(raw_score, score_denom)
        passed = all_pass and not veto and score_denom > 0.0
        return GraderResult(
            passed=passed,
            score=score,
            metrics={
                "entries_total": len(gt),
                "entries_passed": len(gt) - len(failing_keys),
                "failing_keys": failing_keys,
                "hard_fail_triggered": hard_fail_triggered,
                **({"misconfigured_entries": misconfigured} if misconfigured else {}),
            },
            reasoning=(
                f"dict_match ({answer_field}): {'PASS' if passed else 'FAIL'} "
                f"({len(gt) - len(failing_keys)}/{len(gt)} keys passed)"
            ),
            agent_answer=agent_answer,
            field_scores=field_scores,
        )
