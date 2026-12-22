"""Unit tests for all LatchBioBench deterministic graders."""

from __future__ import annotations

import pytest

from latchbiobench.graders import (
    AllOfGrader,
    AnyOfGrader,
    AverageOfGrader,
    DictMatchGrader,
    LabelSetJaccardGrader,
    MarkerGenePrecisionRecallGrader,
    MultipleChoiceGrader,
    NumericRangeGrader,
    NumericToleranceGrader,
    PredicateLeafGrader,
    SpearmanRankCorrelationGrader,
    get_grader,
)


def test_numeric_tolerance_modes() -> None:
    grader = NumericToleranceGrader()
    cfg = {
        "ground_truth": {"a": 100, "b": 10.0, "c": 5.0},
        "tolerances": {
            "a": {"type": "absolute", "lower": 5, "upper": 10},
            "b": {"type": "relative", "value": 0.1},
            "c": {"type": "min", "value": 4.0},
        },
    }
    assert grader.evaluate_answer({"a": 108, "b": 10.5, "c": 4.5}, cfg).passed is True
    assert grader.evaluate_answer({"a": 90, "b": 10.5, "c": 4.5}, cfg).passed is False
    assert grader.evaluate_answer({"a": "105", "b": 10.0, "c": 5.0}, cfg).passed is True


def test_numeric_range_strict_open_interval() -> None:
    grader = NumericRangeGrader()
    cfg = {
        "ground_truth": {"val": 5.0},
        "ranges": {"val": {"min": 4.0, "max": 6.0}},
    }
    assert grader.evaluate_answer({"val": 5.0}, cfg).passed is True
    assert grader.evaluate_answer({"val": 4.0}, cfg).passed is False
    assert grader.evaluate_answer({"val": 6.0}, cfg).passed is False


def test_label_set_jaccard_and_cardinality() -> None:
    grader = LabelSetJaccardGrader()
    cfg = {
        "ground_truth_labels": ["A", "B", "C"],
        "answer_field": "labels",
        "expected_count": 3,
        "scoring": {"pass_threshold": 0.6},
    }
    assert grader.evaluate_answer({"labels": ["A", "B", "C"]}, cfg).passed is True
    assert grader.evaluate_answer({"labels": ["A", "B"]}, cfg).passed is False
    assert grader.evaluate_answer({"labels": ["A", "A", "B"]}, cfg).passed is False


def test_marker_gene_precision_recall() -> None:
    grader = MarkerGenePrecisionRecallGrader()
    cfg = {
        "canonical_markers": ["TP53", "BRCA1", "EGFR"],
        "answer_field": "genes",
        "expected_count": 2,
        "scoring": {"pass_thresholds": {"precision_at_k": 0.5, "recall_at_k": 0.6}},
    }
    assert grader.evaluate_answer({"genes": ["tp53", "brca1"]}, cfg).passed is True
    assert grader.evaluate_answer({"genes": ["tp53", "foo"]}, cfg).passed is False


def test_multiple_choice() -> None:
    grader = MultipleChoiceGrader()
    cfg = {"correct_answers": ["A", "B"]}
    assert grader.evaluate_answer({"answer": "b"}, cfg).passed is True
    assert grader.evaluate_answer({"answer": "C"}, cfg).passed is False


def test_spearman_rank_correlation_with_ties() -> None:
    grader = SpearmanRankCorrelationGrader()
    cfg = {
        "ground_truth": {"c1": 1.0, "c2": 2.0, "c3": 3.0, "c4": 4.0},
        "answer_field": "scores",
        "scoring": {"metric": "spearman", "pass_threshold": 0.8},
    }
    perfect = grader.evaluate_answer({"scores": {"c1": 10, "c2": 20, "c3": 30, "c4": 40}}, cfg)
    assert perfect.passed is True
    assert abs(perfect.metrics["spearman"] - 1.0) < 1e-9

    inverted = grader.evaluate_answer({"scores": {"c1": 40, "c2": 30, "c3": 20, "c4": 10}}, cfg)
    assert inverted.passed is False
    assert abs(inverted.metrics["spearman"] - (-1.0)) < 1e-9


def test_predicate_leaf_jsonpath_and_hard_fail() -> None:
    grader = PredicateLeafGrader()
    gate_cfg = {
        "answer_field": "$.step_0.call",
        "role": "gate",
        "predicate": {"op": "in", "args": ["ATTR", "AL lambda"]},
    }
    assert grader.evaluate_answer({"step_0": {"call": "ATTR"}}, gate_cfg).passed is True
    assert grader.evaluate_answer({"step_0": {"call": "AA"}}, gate_cfg).passed is False

    hf_cfg = {
        "answer_field": "flag",
        "role": "hard_fail",
        "predicate": {"op": "equals", "arg": "forbidden"},
    }
    assert grader.evaluate_answer({"flag": "ok"}, hf_cfg).passed is True
    assert grader.evaluate_answer({"flag": "forbidden"}, hf_cfg).passed is False


def test_dict_match_and_composites() -> None:
    dm = DictMatchGrader()
    dm_cfg = {
        "answer_field": "calls",
        "ground_truth": {
            "P1": {"predicate": {"op": "equals", "arg": "yes"}, "role": "gate"},
            "P2": {
                "fields": {
                    "label": {"predicate": {"op": "in", "args": ["high", "med"]}, "role": "gate"}
                }
            },
        },
    }
    assert (
        dm.evaluate_answer({"calls": {"P1": "yes", "P2": {"label": "high"}}}, dm_cfg).passed is True
    )
    assert (
        dm.evaluate_answer({"calls": {"P1": "no", "P2": {"label": "high"}}}, dm_cfg).passed is False
    )

    avg = AverageOfGrader()
    avg_cfg = {
        "pass_rule": "score_threshold",
        "score_threshold": 0.5,
        "children": [
            {
                "type": "numeric_tolerance",
                "config": {"ground_truth": {"x": 1}, "tolerances": {}},
            },
            {
                "type": "numeric_tolerance",
                "config": {"ground_truth": {"y": 2}, "tolerances": {}},
            },
        ],
    }
    half = avg.evaluate_answer({"x": 1, "y": 999}, avg_cfg)
    assert half.passed is True
    assert half.score == 0.5

    all_of = AllOfGrader()
    assert (
        all_of.evaluate_answer({"x": 1, "y": 999}, {"children": avg_cfg["children"]}).passed
        is False
    )
    assert (
        all_of.evaluate_answer({"x": 1, "y": 2}, {"children": avg_cfg["children"]}).passed is True
    )

    any_of = AnyOfGrader()
    assert (
        any_of.evaluate_answer({"x": 1, "y": 999}, {"children": avg_cfg["children"]}).passed is True
    )


def test_unknown_grader_raises() -> None:
    with pytest.raises(ValueError, match="Unknown grader type"):
        get_grader("totally_unknown")
