"""Marker gene precision/recall and separation graders.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

from typing import Any

from latchbiobench.graders.base import (
    BinaryGrader,
    GraderResult,
    configuration_error_result,
)
from latchbiobench.graders.list_contract import check_list_cardinality
from latchbiobench.graders.number_contract import is_finite_number

_MAX_LISTED_GENES = 1000


def _validate_fraction(value: object, location: str) -> str | None:
    if not is_finite_number(value) or not 0.0 <= float(value) <= 1.0:
        return f"{location} must be a finite number in [0, 1]"
    return None


def _validate_gene_list(value: object, location: str) -> str | None:
    if not isinstance(value, list) or len(value) == 0:
        return f"{location} must be a non-empty list"
    if any(not isinstance(gene, str) or gene.strip() == "" for gene in value):
        return f"{location} must contain only non-empty strings"
    return None


def _answer_failure(agent_answer: object, reason: str) -> GraderResult:
    return GraderResult(
        passed=False,
        metrics={},
        reasoning=reason,
        agent_answer=agent_answer if isinstance(agent_answer, dict) else None,
        score=0.0,
    )


class MarkerGenePrecisionRecallGrader(BinaryGrader):
    """Evaluate predicted marker/candidate lists via Precision@k and Recall@k."""

    def evaluate_answer(self, agent_answer: dict[str, Any], config: dict[str, Any]) -> GraderResult:
        if not isinstance(config, dict):
            return configuration_error_result(
                agent_answer,
                "Marker Gene Precision/Recall",
                "config must be an object",
            )
        canonical_markers = config.get("canonical_markers", config.get("ground_truth_labels"))
        if isinstance(canonical_markers, list):
            err = _validate_gene_list(canonical_markers, "canonical_markers")
            if err is not None:
                return configuration_error_result(agent_answer, "Marker Gene Precision/Recall", err)
        elif isinstance(canonical_markers, dict):
            if len(canonical_markers) == 0:
                return configuration_error_result(
                    agent_answer,
                    "Marker Gene Precision/Recall",
                    "canonical_markers must be a non-empty object",
                )
            for celltype, genes in canonical_markers.items():
                if not isinstance(celltype, str) or celltype.strip() == "":
                    return configuration_error_result(
                        agent_answer,
                        "Marker Gene Precision/Recall",
                        "canonical_markers keys must be non-empty strings",
                    )
                err = _validate_gene_list(genes, f"canonical_markers[{celltype!r}]")
                if err is not None:
                    return configuration_error_result(
                        agent_answer, "Marker Gene Precision/Recall", err
                    )
        else:
            return configuration_error_result(
                agent_answer,
                "Marker Gene Precision/Recall",
                "canonical_markers must be a non-empty list or object",
            )

        scoring = config.get("scoring", {})
        if not isinstance(scoring, dict):
            return configuration_error_result(
                agent_answer,
                "Marker Gene Precision/Recall",
                f"scoring must be an object, got {type(scoring).__name__}",
            )
        thresholds = scoring.get("pass_thresholds", {})
        if not isinstance(thresholds, dict):
            return configuration_error_result(
                agent_answer,
                "Marker Gene Precision/Recall",
                f"pass_thresholds must be an object, got {type(thresholds).__name__}",
            )
        for key in (
            "precision_at_k",
            "recall_at_k",
            "min_precision_per_celltype",
            "min_recall_per_celltype",
        ):
            if key in thresholds:
                err = _validate_fraction(thresholds[key], f"scoring.pass_thresholds.{key}")
                if err is not None:
                    return configuration_error_result(
                        agent_answer, "Marker Gene Precision/Recall", err
                    )

        configured_cardinality = check_list_cardinality([], config.get("expected_count"))
        if configured_cardinality.configuration_error is not None:
            return configuration_error_result(
                agent_answer,
                "Marker Gene Precision/Recall",
                configured_cardinality.configuration_error,
            )
        expected_count = configured_cardinality.expected_count

        answer_field = config.get("answer_field", "top_marker_genes")
        if not isinstance(answer_field, str) or answer_field.strip() == "":
            return configuration_error_result(
                agent_answer,
                "Marker Gene Precision/Recall",
                f"answer_field must be a non-empty string, got {answer_field!r}",
            )

        if not isinstance(agent_answer, dict):
            return _answer_failure(agent_answer, "agent answer must be an object")
        if answer_field not in agent_answer:
            return _answer_failure(
                agent_answer, f"Agent answer missing required field: {answer_field}"
            )

        predicted = agent_answer[answer_field]
        if isinstance(canonical_markers, dict) and isinstance(predicted, dict):
            return self._evaluate_per_celltype(
                predicted,
                canonical_markers,
                thresholds,
                answer_field,
                agent_answer,
                expected_count,
            )

        if isinstance(canonical_markers, dict) and answer_field in canonical_markers:
            canonical_markers = canonical_markers[answer_field]

        if not isinstance(predicted, list) or not isinstance(canonical_markers, list):
            return _answer_failure(
                agent_answer,
                f"{answer_field} has unexpected type {type(predicted).__name__}",
            )
        if any(not isinstance(gene, str) or gene.strip() == "" for gene in predicted):
            return _answer_failure(
                agent_answer, f"{answer_field} must contain only non-empty strings"
            )

        return self._evaluate_flat_list(
            predicted,
            canonical_markers,
            thresholds,
            answer_field,
            agent_answer,
            expected_count,
        )

    def _evaluate_per_celltype(
        self,
        predicted: dict[str, Any],
        canonical_markers: dict[str, list[str]],
        thresholds: dict[str, Any],
        answer_field: str,
        agent_answer: dict[str, Any],
        expected_count: int | None,
    ) -> GraderResult:
        min_precision = float(
            thresholds.get("min_precision_per_celltype", thresholds.get("precision_at_k", 0.50))
        )
        min_recall = float(
            thresholds.get("min_recall_per_celltype", thresholds.get("recall_at_k", 0.50))
        )
        min_celltypes_passing = int(thresholds.get("min_celltypes_passing", len(canonical_markers)))

        celltype_results: dict[str, Any] = {}
        celltypes_passing = 0
        for celltype, canonical_genes in canonical_markers.items():
            predicted_genes = predicted.get(celltype, [])
            if not isinstance(predicted_genes, list) or any(
                not isinstance(g, str) or g.strip() == "" for g in predicted_genes
            ):
                celltype_results[celltype] = {
                    "pass": False,
                    "precision": 0.0,
                    "recall": 0.0,
                    "precision_pass": False,
                    "recall_pass": False,
                }
                continue
            normalized_predicted = [g.lower() for g in predicted_genes]
            cardinality = check_list_cardinality(normalized_predicted, expected_count)
            k = (
                cardinality.expected_count
                if cardinality.expected_count is not None
                else len(predicted_genes)
            )
            scored = (
                normalized_predicted[:k]
                if cardinality.expected_count is not None
                else normalized_predicted
            )
            canonical_set = {g.lower() for g in canonical_genes}
            tp = canonical_set & set(scored)
            precision = len(tp) / k if k > 0 else 0.0
            recall = len(tp) / len(canonical_set) if canonical_set else 1.0
            precision_pass = precision >= min_precision
            recall_pass = recall >= min_recall
            ok = precision_pass and recall_pass and cardinality.passed
            if ok:
                celltypes_passing += 1
            celltype_results[celltype] = {
                "pass": ok,
                "precision": precision,
                "recall": recall,
                "precision_pass": precision_pass,
                "recall_pass": recall_pass,
                "true_positives": sorted(tp),
            }

        passed = celltypes_passing >= min_celltypes_passing
        return GraderResult(
            passed=passed,
            metrics={
                "celltypes_passing": celltypes_passing,
                "total_celltypes": len(canonical_markers),
                "min_celltypes_passing": min_celltypes_passing,
                "min_precision_per_celltype": min_precision,
                "min_recall_per_celltype": min_recall,
                "per_celltype": celltype_results,
                "answer_field_used": answer_field,
            },
            reasoning=(
                f"Marker Gene Per-Celltype: {'PASS' if passed else 'FAIL'} "
                f"({celltypes_passing}/{len(canonical_markers)})"
            ),
            agent_answer=agent_answer,
            score=1.0 if passed else 0.0,
        )

    def _evaluate_flat_list(
        self,
        predicted_genes: list[str],
        canonical_markers: list[str],
        thresholds: dict[str, Any],
        answer_field: str,
        agent_answer: dict[str, Any],
        expected_count: int | None,
    ) -> GraderResult:
        precision_threshold = float(thresholds.get("precision_at_k", 0.60))
        recall_threshold = float(thresholds.get("recall_at_k", 0.50))

        normalized_predicted = [g.lower() for g in predicted_genes]
        cardinality = check_list_cardinality(normalized_predicted, expected_count)
        k = (
            cardinality.expected_count
            if cardinality.expected_count is not None
            else len(predicted_genes)
        )
        scored = (
            normalized_predicted[:k]
            if cardinality.expected_count is not None
            else normalized_predicted
        )
        canonical_set = {str(g).lower() for g in canonical_markers}
        predicted_set = set(scored)
        tp = canonical_set & predicted_set
        fp = predicted_set - canonical_set
        fn = canonical_set - predicted_set

        precision_at_k = len(tp) / k if k > 0 else 0.0
        recall_at_k = len(tp) / len(canonical_set) if canonical_set else 0.0
        precision_pass = precision_at_k >= precision_threshold
        recall_pass = recall_at_k >= recall_threshold
        passed = precision_pass and recall_pass and cardinality.passed

        metrics = {
            "k": k,
            "precision_at_k": precision_at_k,
            "recall_at_k": recall_at_k,
            "precision_threshold": precision_threshold,
            "recall_threshold": recall_threshold,
            "true_positives": sorted(tp)[:_MAX_LISTED_GENES],
            "false_positives": sorted(fp)[:_MAX_LISTED_GENES],
            "false_negatives": sorted(fn)[:_MAX_LISTED_GENES],
            "num_true_positives": len(tp),
            "num_canonical_markers": len(canonical_set),
            "submitted_count": cardinality.submitted_count,
            "unique_count": cardinality.unique_count,
            "expected_count": cardinality.expected_count,
            "cardinality_pass": cardinality.passed,
            "precision_pass": precision_pass,
            "recall_pass": recall_pass,
            "answer_field_used": answer_field,
        }
        lines = [
            f"Marker Gene Precision/Recall: {'PASS' if passed else 'FAIL'}",
            f"  {'+' if precision_pass else 'x'} Precision@{k}: {precision_at_k:.3f} (threshold: {precision_threshold:.3f})",
            f"  {'+' if recall_pass else 'x'} Recall@{k}: {recall_at_k:.3f} (threshold: {recall_threshold:.3f})",
        ]
        return GraderResult(
            passed=passed,
            metrics=metrics,
            reasoning="\n".join(lines),
            agent_answer=agent_answer,
            score=1.0 if passed else 0.0,
        )
