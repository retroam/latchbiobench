"""Deterministic and rubric grader registry for LatchBioBench.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

from typing import Any

from inspect_ai.model import Model

from latchbiobench.graders.base import (
    MISSING,
    BinaryGrader,
    GraderResult,
    get_nested_value,
    normalize_score,
)
from latchbiobench.graders.composite import (
    AllOfGrader,
    AnyOfGrader,
    AverageOfGrader,
    DictMatchGrader,
    evaluate_composite_predicate_leaf,
)
from latchbiobench.graders.label_set import LabelSetJaccardGrader
from latchbiobench.graders.marker_gene import MarkerGenePrecisionRecallGrader
from latchbiobench.graders.multiple_choice import MultipleChoiceGrader
from latchbiobench.graders.numeric import NumericRangeGrader, NumericToleranceGrader
from latchbiobench.graders.predicate import PredicateLeafGrader
from latchbiobench.graders.rank_correlation import (
    RankingGrader,
    SpearmanRankCorrelationGrader,
)
from latchbiobench.graders.rubric import (
    DEFAULT_VERDICT_RETRIES,
    RubricGradingError,
    evaluate_rubric,
)

GRADER_REGISTRY: dict[str, type[BinaryGrader]] = {
    "numeric_tolerance": NumericToleranceGrader,
    "numeric_range": NumericRangeGrader,
    "label_set_jaccard": LabelSetJaccardGrader,
    "jaccard_label_set": LabelSetJaccardGrader,
    "marker_gene_precision_recall": MarkerGenePrecisionRecallGrader,
    "multiple_choice": MultipleChoiceGrader,
    "ranking": RankingGrader,
    "spearman_rank_correlation": SpearmanRankCorrelationGrader,
    "predicate_leaf": PredicateLeafGrader,
    "all_of": AllOfGrader,
    "composite": AllOfGrader,
    "average_of": AverageOfGrader,
    "any_of": AnyOfGrader,
    "dict_match": DictMatchGrader,
}


def get_grader(grader_type: str) -> BinaryGrader:
    """Instantiate a deterministic grader class by type name."""
    if grader_type not in GRADER_REGISTRY:
        raise ValueError(
            f"Unknown grader type: {grader_type}. Available: {sorted(GRADER_REGISTRY.keys())}"
        )
    return GRADER_REGISTRY[grader_type]()


async def evaluate_grader_spec(
    agent_answer: dict[str, Any],
    spec: dict[str, Any],
    *,
    judge_model: Model | None = None,
) -> GraderResult:
    """Evaluate a single ``{"type": ..., "config": ...}`` grader spec (sync or async)."""
    grader_type = spec.get("type")
    config = spec.get("config", {})
    if not isinstance(grader_type, str) or not isinstance(config, dict):
        return GraderResult(
            passed=False,
            metrics={"configuration_error": "invalid grader spec"},
            reasoning=f"Invalid grader spec: {spec!r}",
            agent_answer=agent_answer,
            score=0.0,
        )

    if grader_type == "rubric":
        return await evaluate_rubric(agent_answer, config, judge_model=judge_model)
    if grader_type in ("all_of", "composite"):
        return await AllOfGrader().evaluate_answer_async(
            agent_answer, config, judge_model=judge_model
        )
    if grader_type == "average_of":
        return await AverageOfGrader().evaluate_answer_async(
            agent_answer, config, judge_model=judge_model
        )
    if grader_type == "any_of":
        return await AnyOfGrader().evaluate_answer_async(
            agent_answer, config, judge_model=judge_model
        )

    grader = get_grader(grader_type)
    return grader.evaluate_answer(agent_answer, config)


async def evaluate_task_graders(
    agent_answer: dict[str, Any],
    *,
    grader: dict[str, Any] | None = None,
    graders: list[dict[str, Any]] | None = None,
    scoring: dict[str, Any] | None = None,
    judge_model: Model | None = None,
) -> GraderResult:
    """Evaluate a task's top-level ``grader`` or ``graders[]`` + ``scoring`` policy."""
    if grader is not None:
        return await evaluate_grader_spec(agent_answer, grader, judge_model=judge_model)

    if not graders:
        return GraderResult(
            passed=False,
            metrics={"configuration_error": "sample has neither grader nor graders"},
            reasoning="Sample is missing grader metadata.",
            agent_answer=agent_answer,
            score=0.0,
        )

    if len(graders) == 1:
        return await evaluate_grader_spec(agent_answer, graders[0], judge_model=judge_model)

    sub_results: list[tuple[dict[str, Any], GraderResult]] = []
    for spec in graders:
        res = await evaluate_grader_spec(agent_answer, spec, judge_model=judge_model)
        sub_results.append((spec, res))

    total_weight = 0.0
    weighted_score = 0.0
    all_passed = True
    lines: list[str] = []
    sub_metrics: list[dict[str, Any]] = []

    for idx, (spec, res) in enumerate(sub_results):
        weight = float(spec.get("points", 1.0))
        norm = res.normalized_score()
        total_weight += weight
        weighted_score += weight * norm
        if not res.passed:
            all_passed = False
        first_line = res.reasoning.splitlines()[0] if res.reasoning else spec.get("type", "?")
        lines.append(
            f"  {'+' if res.passed else 'x'} [{idx}] {spec.get('type')}: "
            f"{first_line} (norm={norm:.3f}, weight={weight:.2f})"
        )
        sub_metrics.append(
            {
                "index": idx,
                "type": spec.get("type"),
                "passed": res.passed,
                "score": norm,
                "weight": weight,
                "metrics": res.metrics,
            }
        )

    overall_score = normalize_score(weighted_score, total_weight)
    pass_rule = (scoring or {}).get("pass_rule", "all")
    if pass_rule == "all":
        passed = all_passed
    elif pass_rule == "score_threshold":
        threshold = float((scoring or {}).get("score_threshold", 1.0))
        passed = overall_score >= threshold
    else:
        passed = all_passed

    header = (
        f"Multi-Grader [{pass_rule}]: {'PASS' if passed else 'FAIL'} "
        f"(score={overall_score:.3f}, {sum(1 for _, r in sub_results if r.passed)}/{len(sub_results)} passed)"
    )
    return GraderResult(
        passed=passed,
        score=overall_score,
        metrics={
            "pass_rule": pass_rule,
            "num_graders": len(sub_results),
            "num_passed": sum(1 for _, r in sub_results if r.passed),
            "sub_graders": sub_metrics,
        },
        reasoning="\n".join([header, *lines]),
        agent_answer=agent_answer,
    )


__all__ = [
    "DEFAULT_VERDICT_RETRIES",
    "GRADER_REGISTRY",
    "MISSING",
    "AllOfGrader",
    "AnyOfGrader",
    "AverageOfGrader",
    "BinaryGrader",
    "DictMatchGrader",
    "GraderResult",
    "LabelSetJaccardGrader",
    "MarkerGenePrecisionRecallGrader",
    "MultipleChoiceGrader",
    "NumericRangeGrader",
    "NumericToleranceGrader",
    "PredicateLeafGrader",
    "RankingGrader",
    "RubricGradingError",
    "SpearmanRankCorrelationGrader",
    "evaluate_composite_predicate_leaf",
    "evaluate_grader_spec",
    "evaluate_rubric",
    "evaluate_task_graders",
    "get_grader",
    "get_nested_value",
    "normalize_score",
]
