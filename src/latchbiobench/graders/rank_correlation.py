"""Spearman rank correlation and top-fraction recall graders.

Pure-Python rank correlation with average tie-breaking (matching
``scipy.stats.spearmanr``), avoiding a heavy host scipy dependency.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

import math
from fractions import Fraction
from math import ceil
from typing import Any

from latchbiobench.graders.base import (
    BinaryGrader,
    GraderResult,
    configuration_error_result,
)
from latchbiobench.graders.number_contract import is_finite_number

MIN_CANDIDATES = 3
RECALL_OPTIONS = {"metric", "top_fraction", "direction", "pass_threshold", "continuous"}


def _validate_value_map(value: object, location: str) -> str | None:
    if not isinstance(value, dict) or len(value) == 0:
        return f"{location} must be a non-empty object of candidate id -> number"
    for candidate_id, candidate_value in value.items():
        if not isinstance(candidate_id, str) or candidate_id.strip() == "":
            return f"{location} candidate ids must be non-empty strings"
        if not is_finite_number(candidate_value):
            return f"{location}[{candidate_id!r}] must be a finite number"
    return None


def _average_ranks(values: list[float]) -> list[float]:
    """Compute 1-based average ranks (identical to ``scipy.stats.rankdata``)."""
    n = len(values)
    order = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(
    predicted: dict[str, Any], measured: dict[str, Any], candidate_ids: list[str]
) -> float:
    rx = _average_ranks([float(predicted[c]) for c in candidate_ids])
    ry = _average_ranks([float(measured[c]) for c in candidate_ids])
    n = len(candidate_ids)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(rx, ry, strict=True))
    var_x = sum((x - mean_x) ** 2 for x in rx)
    var_y = sum((y - mean_y) ** 2 for y in ry)
    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        return float("nan")
    return cov / denom


def _top_weights(values: list[float], k: int, higher: bool) -> tuple[list[int], int]:
    cutoff = sorted(values, reverse=higher)[k - 1]
    better = [v > cutoff if higher else v < cutoff for v in values]
    tied = values.count(cutoff)
    remaining = k - sum(better)
    weights = [
        remaining if v == cutoff else tied * int(b) for v, b in zip(values, better, strict=True)
    ]
    return weights, tied


def _recall_at_fraction(
    predicted: dict[str, Any],
    measured: dict[str, Any],
    ids: list[str],
    fraction: float,
    direction: str,
) -> tuple[float, int]:
    k = ceil(Fraction(str(fraction)) * len(ids))
    higher = direction == "higher"
    truth, truth_scale = _top_weights([float(measured[c]) for c in ids], k, higher)
    guesses, guess_scale = _top_weights([float(predicted[c]) for c in ids], k, higher)
    overlap = sum(t * g for t, g in zip(truth, guesses, strict=True))
    return overlap / (k * truth_scale * guess_scale), k


class RankingGrader(BinaryGrader):
    """Compare per-candidate predictions against measured values via Spearman or top-k recall."""

    grader_name = "Ranking"
    default_metric: str | None = None

    def _answer_failure(self, agent_answer: object, reason: str) -> GraderResult:
        return GraderResult(
            passed=False,
            metrics={},
            reasoning=f"{self.grader_name}: FAIL\n\n  x {reason}",
            agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
            score=0.0,
        )

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        if not isinstance(config, dict):
            return configuration_error_result(
                agent_answer, self.grader_name, "config must be an object"
            )

        ground_truth = config.get("ground_truth")
        gt_err = _validate_value_map(ground_truth, "ground_truth")
        if gt_err is not None:
            return configuration_error_result(agent_answer, self.grader_name, gt_err)
        assert isinstance(ground_truth, dict)
        if len(ground_truth) < MIN_CANDIDATES:
            return configuration_error_result(
                agent_answer,
                self.grader_name,
                f"ground_truth must have at least {MIN_CANDIDATES} candidates",
            )
        if len({float(v) for v in ground_truth.values()}) < 2:
            return configuration_error_result(
                agent_answer, self.grader_name, "ground_truth values are all identical"
            )
        candidate_ids = sorted(ground_truth)

        baseline_predictions = config.get("baseline_predictions")
        if baseline_predictions is not None:
            b_err = _validate_value_map(baseline_predictions, "baseline_predictions")
            if b_err is not None:
                return configuration_error_result(agent_answer, self.grader_name, b_err)
            assert isinstance(baseline_predictions, dict)
            if set(baseline_predictions) != set(ground_truth):
                return configuration_error_result(
                    agent_answer,
                    self.grader_name,
                    "baseline_predictions must cover exactly the ground_truth candidates",
                )

        scoring = config.get("scoring", {})
        if not isinstance(scoring, dict):
            return configuration_error_result(
                agent_answer, self.grader_name, "scoring must be an object"
            )

        metric = scoring.get("metric", self.default_metric)
        if metric not in ("spearman", "recall_at_fraction"):
            return configuration_error_result(
                agent_answer,
                self.grader_name,
                f"Unsupported or missing scoring.metric: {metric!r}",
            )
        continuous = scoring.get("continuous", False)
        if not isinstance(continuous, bool):
            return configuration_error_result(
                agent_answer, self.grader_name, "scoring.continuous must be a boolean"
            )

        pass_threshold = scoring.get("pass_threshold")
        margin = scoring.get("margin", 0.0)
        fraction = scoring.get("top_fraction")
        direction = scoring.get("direction")

        if pass_threshold is not None and not is_finite_number(pass_threshold):
            return configuration_error_result(
                agent_answer,
                self.grader_name,
                "scoring.pass_threshold must be a finite number",
            )
        if not is_finite_number(margin) or float(margin) < 0:
            return configuration_error_result(
                agent_answer,
                self.grader_name,
                "scoring.margin must be a non-negative number",
            )
        if metric == "recall_at_fraction":
            if not is_finite_number(fraction) or not 0.0 < float(fraction) <= 1.0:
                return configuration_error_result(
                    agent_answer,
                    self.grader_name,
                    "scoring.top_fraction must be a finite number in (0, 1]",
                )
            if direction not in ("higher", "lower"):
                return configuration_error_result(
                    agent_answer,
                    self.grader_name,
                    f"scoring.direction must be 'higher' or 'lower', got {direction!r}",
                )
        if (
            baseline_predictions is not None
            and metric == "spearman"
            and len({float(v) for v in baseline_predictions.values()}) < 2
        ):
            return configuration_error_result(
                agent_answer,
                self.grader_name,
                "baseline_predictions values are all identical",
            )

        allow_extra_ids = config.get("allow_extra_ids", False)
        if not isinstance(allow_extra_ids, bool):
            return configuration_error_result(
                agent_answer, self.grader_name, "allow_extra_ids must be a boolean"
            )

        required_total_count = config.get("required_total_count")
        if required_total_count is not None and (
            isinstance(required_total_count, bool)
            or not isinstance(required_total_count, int)
            or required_total_count < len(ground_truth)
        ):
            return configuration_error_result(
                agent_answer,
                self.grader_name,
                "required_total_count must be an integer >= len(ground_truth)",
            )

        answer_field = config.get("answer_field", "predictions")
        if not isinstance(answer_field, str) or answer_field.strip() == "":
            return configuration_error_result(
                agent_answer,
                self.grader_name,
                "answer_field must be a non-empty string",
            )

        if not isinstance(agent_answer, dict):
            return self._answer_failure(agent_answer, "agent answer must be an object")
        if answer_field not in agent_answer:
            return self._answer_failure(
                agent_answer, f"Agent answer missing required field: {answer_field}"
            )

        predicted = agent_answer[answer_field]
        extra: list[str] = []
        if allow_extra_ids:
            if not isinstance(predicted, dict):
                return self._answer_failure(
                    agent_answer,
                    f"agent_answer.{answer_field} must be a non-empty object",
                )
            if required_total_count is not None:
                full_err = _validate_value_map(predicted, f"agent_answer.{answer_field}")
                if full_err is not None:
                    return self._answer_failure(agent_answer, full_err)
                if len(predicted) != required_total_count:
                    return self._answer_failure(
                        agent_answer,
                        f"{answer_field} must cover all {required_total_count} candidates, "
                        f"got {len(predicted)}",
                    )
            missing = sorted(set(ground_truth) - set(predicted))
            if missing:
                return self._answer_failure(
                    agent_answer,
                    f"{answer_field} missing {len(missing)} required candidates",
                )
            extra = sorted(set(predicted) - set(ground_truth))
            predicted = {c: predicted[c] for c in candidate_ids}

        pred_err = _validate_value_map(predicted, f"agent_answer.{answer_field}")
        if pred_err is not None:
            return self._answer_failure(agent_answer, pred_err)
        assert isinstance(predicted, dict)

        if not allow_extra_ids:
            missing = sorted(set(ground_truth) - set(predicted))
            extra = sorted(set(predicted) - set(ground_truth))
            if missing or extra:
                return self._answer_failure(
                    agent_answer,
                    f"{answer_field} must cover exactly the candidate pool "
                    f"(missing={len(missing)}, unexpected={len(extra)})",
                )

        if len({float(v) for v in predicted.values()}) < 2:
            return self._answer_failure(
                agent_answer,
                "all predictions are identical; Spearman correlation is undefined",
            )

        spearman = _spearman(predicted, ground_truth, candidate_ids)
        value = spearman
        label = "Spearman"
        recall_metrics: dict[str, Any] = {}
        if metric == "recall_at_fraction":
            assert is_finite_number(fraction)
            assert isinstance(direction, str)
            value, k = _recall_at_fraction(
                predicted, ground_truth, candidate_ids, float(fraction), direction
            )
            label = f"Recall at top {float(fraction):.2%} ({direction} first, k={k})"
            recall_metrics = {
                "recall_at_fraction": value,
                "top_fraction": float(fraction),
                "direction": direction,
                "k": k,
            }

        baseline_spearman: float | None = None
        if baseline_predictions is not None:
            raw_baseline_spearman = _spearman(baseline_predictions, ground_truth, candidate_ids)
            baseline_spearman = None if math.isnan(raw_baseline_spearman) else raw_baseline_spearman
            if metric == "recall_at_fraction":
                assert is_finite_number(fraction)
                assert isinstance(direction, str)
                baseline_value, _ = _recall_at_fraction(
                    baseline_predictions,
                    ground_truth,
                    candidate_ids,
                    float(fraction),
                    direction,
                )
            else:
                assert baseline_spearman is not None
                baseline_value = baseline_spearman
            threshold = baseline_value + float(margin)
            passed = value > threshold
            comparator = ">"
        elif pass_threshold is not None:
            threshold = float(pass_threshold) + float(margin)
            passed = value >= threshold
            comparator = ">="
        else:
            threshold = float(margin)
            passed = value > threshold
            comparator = ">"

        score = min(1.0, max(0.0, value)) if continuous else (1.0 if passed else 0.0)
        metrics: dict[str, Any] = {
            **recall_metrics,
            "spearman": spearman,
            "threshold": threshold,
            "baseline_spearman": baseline_spearman,
            "spearman_minus_baseline": (
                None if baseline_spearman is None else spearman - baseline_spearman
            ),
            "margin": float(margin),
            "continuous": continuous,
            "n_candidates": len(candidate_ids),
            "n_ignored_extra_ids": len(extra),
            "answer_field": answer_field,
        }
        reasoning = (
            f"{self.grader_name}: {'PASS' if passed else 'FAIL'}\n\n"
            f"  {'+' if passed else 'x'} {label}: {value:.3f} "
            f"(need {comparator} {threshold:.3f}, n={len(candidate_ids)})"
        )
        return GraderResult(
            passed=passed,
            metrics=metrics,
            reasoning=reasoning,
            agent_answer=agent_answer,
            score=score,
        )


class SpearmanRankCorrelationGrader(RankingGrader):
    """Spearman rank correlation grader (default metric = ``spearman``)."""

    grader_name = "Spearman Rank Correlation"
    default_metric = "spearman"
