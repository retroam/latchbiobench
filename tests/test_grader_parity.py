"""Independent specification-based parity tests for all deterministic graders (Issue 7).

All expected outcomes in this file are derived independently by hand from each
grader's mathematical and behavioral specification rather than synthesized from
the grader configs via ``build_gold_answer()``. They cover boundary values,
partial credit, malformed answers, configuration errors, and hard-fail vetoes
across every deterministic grader in ``GRADER_REGISTRY``, plus independent spot
checks against real benchmark task specifications.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from latchbiobench.data_manifest import TASKS_DIR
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
    RankingGrader,
    SpearmanRankCorrelationGrader,
    evaluate_task_graders,
    get_grader,
)


def _assert_json_safe(obj: Any) -> None:
    """Verify a metrics dict contains no NaN/Inf floats when serialized strictly."""
    json.dumps(obj, allow_nan=False)


# ---------------------------------------------------------------------------
# 1. NumericToleranceGrader
# ---------------------------------------------------------------------------


class TestNumericToleranceParity:
    def test_exact_boundaries_across_all_modes(self) -> None:
        grader = NumericToleranceGrader()
        cfg = {
            "ground_truth": {
                "sym": 10.0,
                "asym": 100.0,
                "rel": 50.0,
                "rel_zero": 0.0,
                "lo": 5.0,
                "hi": 5.0,
                "nested.val": 2.5,
            },
            "tolerances": {
                "sym": {"type": "absolute", "value": 0.5},
                "asym": {"type": "absolute", "lower": 3.0, "upper": 7.0},
                "rel": {"type": "relative", "value": 0.1},
                "rel_zero": {"type": "relative", "value": 0.05},
                "lo": {"type": "min", "value": 4.0},
                "hi": {"type": "max", "value": 6.0},
                "nested.val": {"type": "absolute", "value": 0.0},
            },
        }

        # Exact inclusive lower boundaries pass
        lower_ok = grader.evaluate_answer(
            {
                "sym": 9.5,
                "asym": 97.0,
                "rel": 45.0,
                "rel_zero": 0.0,
                "lo": 4.0,
                "hi": 6.0,
                "nested": {"val": 2.5},
            },
            cfg,
        )
        assert lower_ok.passed is True
        assert lower_ok.score == 1.0

        # Exact inclusive upper boundaries pass
        upper_ok = grader.evaluate_answer(
            {
                "sym": 10.5,
                "asym": 107.0,
                "rel": 55.0,
                "rel_zero": 0.0,
                "lo": 100.0,
                "hi": -100.0,
                "nested": {"val": "2.5"},
            },
            cfg,
        )
        assert upper_ok.passed is True
        assert upper_ok.score == 1.0

        # Just outside each boundary fails individually
        just_outside: list[tuple[str, Any]] = [
            ("sym", 10.5001),
            ("asym", 96.9999),
            ("asym", 107.0001),
            ("rel", 55.001),
            ("rel_zero", 1e-9),
            ("lo", 3.9999),
            ("hi", 6.0001),
        ]
        base = {
            "sym": 10.0,
            "asym": 100.0,
            "rel": 50.0,
            "rel_zero": 0.0,
            "lo": 5.0,
            "hi": 5.0,
            "nested": {"val": 2.5},
        }
        for field, bad_val in just_outside:
            ans = dict(base)
            ans[field] = bad_val
            res = grader.evaluate_answer(ans, cfg)
            assert res.passed is False, f"{field}={bad_val} should fail"
            assert res.score == pytest.approx(6 / 7)
            assert res.field_scores[field] == 0.0

    def test_top_level_shared_tolerance_and_partial_credit(self) -> None:
        grader = NumericToleranceGrader()
        cfg = {
            "ground_truth": {"a": 10, "b": 20, "c": 30, "d": 40},
            "tolerances": {"type": "absolute", "value": 1},
        }
        res = grader.evaluate_answer({"a": 11, "b": 19, "c": 32, "d": 38}, cfg)
        assert res.passed is False
        assert res.score == pytest.approx(0.5)
        assert res.field_scores == {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0}

    def test_malformed_answers_and_config_errors(self) -> None:
        grader = NumericToleranceGrader()
        cfg = {
            "ground_truth": {"x": 10.0},
            "tolerances": {"x": {"type": "absolute", "value": 1.0}},
        }
        for bad_ans in (
            "not-a-dict",
            None,
            [],
            {},
            {"x": None},
            {"x": "not-a-number"},
            {"x": "nan"},
            {"x": "inf"},
            {"x": "-inf"},
            {"x": float("nan")},
            {"x": float("inf")},
            {"x": [10.0]},
            {"x": {"v": 10.0}},
        ):
            res = grader.evaluate_answer(bad_ans, cfg)  # type: ignore[arg-type]
            assert res.passed is False
            assert res.score == 0.0
            _assert_json_safe(res.metrics)

        # Invalid configs fail closed with configuration_error
        for bad_cfg in (
            {"ground_truth": {}},
            {"ground_truth": {"x": True}},
            {"ground_truth": {"x": float("nan")}},
            {
                "ground_truth": {"x": 1.0},
                "tolerances": {"x": {"type": "absolute", "value": -0.1}},
            },
            {
                "ground_truth": {"x": 1.0},
                "tolerances": {"x": {"type": "absolute", "lower": 1.0}},
            },
            {
                "ground_truth": {"x": 1.0},
                "tolerances": {"x": {"type": "relative", "lower": 0.1, "upper": 0.1}},
            },
        ):
            res = grader.evaluate_answer({"x": 1.0}, bad_cfg)
            assert res.passed is False
            assert "configuration_error" in res.metrics


# ---------------------------------------------------------------------------
# 2. NumericRangeGrader
# ---------------------------------------------------------------------------


class TestNumericRangeParity:
    def test_strict_open_interval_boundaries_and_partial_credit(self) -> None:
        grader = NumericRangeGrader()
        cfg = {
            "ground_truth": {"pos": 5.0, "neg": -1.631, "zero": 0.0},
            "ranges": {
                "pos": {"min": 4.0, "max": 6.0},
                "neg": {"min": -1.8, "max": -1.52},
                "zero": {"min": -0.5, "max": 0.5},
            },
        }
        assert (
            grader.evaluate_answer({"pos": 4.0001, "neg": -1.7999, "zero": 0.4999}, cfg).passed
            is True
        )
        # Exact endpoints must FAIL (strict open interval)
        end_lo = grader.evaluate_answer({"pos": 4.0, "neg": -1.6, "zero": 0.0}, cfg)
        assert end_lo.passed is False
        assert end_lo.score == pytest.approx(2 / 3)
        assert end_lo.field_scores == {"pos": 0.0, "neg": 1.0, "zero": 1.0}

        end_hi = grader.evaluate_answer({"pos": 5.0, "neg": -1.52, "zero": 0.5}, cfg)
        assert end_hi.passed is False
        assert end_hi.score == pytest.approx(1 / 3)

    def test_malformed_answers_json_safe_and_invalid_configs(self) -> None:
        grader = NumericRangeGrader()
        cfg = {
            "ground_truth": {"v": 5.0},
            "ranges": {"v": {"min": 4.0, "max": 6.0}},
        }
        for bad_ans in (
            None,
            [],
            {},
            {"v": None},
            {"v": "abc"},
            {"v": "nan"},
            {"v": "inf"},
            {"v": float("nan")},
            {"v": float("-inf")},
        ):
            res = grader.evaluate_answer(bad_ans, cfg)  # type: ignore[arg-type]
            assert res.passed is False
            assert res.score == 0.0
            _assert_json_safe(res.metrics)

        # Ground truth on boundary or min >= max -> config error
        for bad_cfg in (
            {"ground_truth": {"v": 4.0}, "ranges": {"v": {"min": 4.0, "max": 6.0}}},
            {"ground_truth": {"v": 5.0}, "ranges": {"v": {"min": 6.0, "max": 4.0}}},
            {"ground_truth": {"v": 5.0}, "ranges": {}},
        ):
            res = grader.evaluate_answer({"v": 5.0}, bad_cfg)
            assert res.passed is False
            assert "configuration_error" in res.metrics


# ---------------------------------------------------------------------------
# 3. LabelSetJaccardGrader
# ---------------------------------------------------------------------------


class TestLabelSetJaccardParity:
    def test_exact_jaccard_boundary_case_sensitivity_and_alias(self) -> None:
        grader = get_grader("jaccard_label_set")
        assert isinstance(grader, LabelSetJaccardGrader)
        cfg = {
            "ground_truth_labels": ["A", "B", "C"],
            "answer_field": "labels",
            "scoring": {"pass_threshold": 2 / 3},
        }
        # |{A,B} ∩ {A,B,C}| / |{A,B,C}| = 2/3 == threshold -> PASS
        at_thr = grader.evaluate_answer({"labels": ["A", "B"]}, cfg)
        assert at_thr.passed is True
        assert at_thr.score == 1.0
        assert at_thr.metrics["jaccard_index"] == pytest.approx(2 / 3)
        assert at_thr.metrics["false_negatives"] == ["C"]

        # |{A,B,D} ∩ {A,B,C}| / |{A,B,C,D}| = 2/4 = 0.5 < 2/3 -> FAIL
        below = grader.evaluate_answer({"labels": ["A", "B", "D"]}, cfg)
        assert below.passed is False
        assert below.score == 0.0
        assert below.metrics["jaccard_index"] == pytest.approx(0.5)
        assert below.metrics["false_positives"] == ["D"]

        # Case-sensitive: lowercase does not match uppercase
        wrong_case = grader.evaluate_answer({"labels": ["a", "b", "c"]}, cfg)
        assert wrong_case.passed is False
        assert wrong_case.metrics["jaccard_index"] == 0.0

    def test_expected_count_and_malformed_answers(self) -> None:
        grader = LabelSetJaccardGrader()
        cfg = {
            "ground_truth_labels": ["X", "Y", "Z"],
            "answer_field": "items",
            "expected_count": 2,
            "scoring": {"pass_threshold": 0.5},
        }
        # 2 unique items, Jaccard = 2/3 >= 0.5 -> PASS
        assert grader.evaluate_answer({"items": ["X", "Y"]}, cfg).passed is True
        # Duplicate items (len=2, unique=1 != 2) -> FAIL even if Jaccard ok
        dup = grader.evaluate_answer({"items": ["X", "X"]}, cfg)
        assert dup.passed is False
        assert dup.metrics["cardinality_pass"] is False
        # Too many items (len=3 != 2) -> FAIL even with Jaccard = 1.0
        too_many = grader.evaluate_answer({"items": ["X", "Y", "Z"]}, cfg)
        assert too_many.passed is False
        assert too_many.metrics["jaccard_index"] == 1.0
        assert too_many.metrics["cardinality_pass"] is False

        for bad_ans in (
            "not-a-dict",
            {},
            {"items": "X"},
            {"items": [None]},
            {"items": [{"a": 1}]},
            {"items": [float("nan")]},
        ):
            res = grader.evaluate_answer(bad_ans, cfg)  # type: ignore[arg-type]
            assert res.passed is False
            assert res.score == 0.0


# ---------------------------------------------------------------------------
# 4. MarkerGenePrecisionRecallGrader
# ---------------------------------------------------------------------------


class TestMarkerGenePrecisionRecallParity:
    def test_flat_list_boundaries_duplicates_and_expected_count(self) -> None:
        grader = MarkerGenePrecisionRecallGrader()
        cfg = {
            "canonical_markers": ["TP53", "BRCA1", "EGFR", "KRAS"],
            "answer_field": "genes",
            "scoring": {"pass_thresholds": {"precision_at_k": 0.75, "recall_at_k": 0.75}},
        }
        # 3 TP out of 4 predicted & 4 canonical -> P=0.75, R=0.75 -> PASS
        at_thr = grader.evaluate_answer({"genes": ["tp53", "BRCA1", "egfr", "NOISE"]}, cfg)
        assert at_thr.passed is True
        assert at_thr.metrics["precision_at_k"] == pytest.approx(0.75)
        assert at_thr.metrics["recall_at_k"] == pytest.approx(0.75)

        # Duplicate predictions inflate k=4 while unique TP=2 -> P=0.5, R=0.5 -> FAIL
        dups = grader.evaluate_answer({"genes": ["TP53", "tp53", "BRCA1", "brca1"]}, cfg)
        assert dups.passed is False
        assert dups.metrics["precision_at_k"] == pytest.approx(0.5)
        assert dups.metrics["recall_at_k"] == pytest.approx(0.5)

        # expected_count=3 rejects 4 predictions even if all 4 are canonical
        cfg_k = {
            **cfg,
            "expected_count": 3,
            "scoring": {"pass_thresholds": {"precision_at_k": 1.0, "recall_at_k": 0.75}},
        }
        assert grader.evaluate_answer({"genes": ["TP53", "BRCA1", "EGFR"]}, cfg_k).passed is True
        over = grader.evaluate_answer({"genes": ["TP53", "BRCA1", "EGFR", "KRAS"]}, cfg_k)
        assert over.passed is False
        assert over.metrics["cardinality_pass"] is False

    def test_per_celltype_and_malformed_answers(self) -> None:
        grader = MarkerGenePrecisionRecallGrader()
        cfg = {
            "canonical_markers": {
                "T_cell": ["CD3D", "CD3E"],
                "B_cell": ["MS4A1", "CD79A"],
            },
            "answer_field": "markers",
            "scoring": {
                "pass_thresholds": {
                    "min_recall_per_celltype": 0.5,
                    "min_celltypes_passing": 2,
                }
            },
        }
        res_ok = grader.evaluate_answer(
            {"markers": {"T_cell": ["cd3d"], "B_cell": ["ms4a1", "EXTRA"]}}, cfg
        )
        assert res_ok.passed is True
        assert res_ok.metrics["celltypes_passing"] == 2

        res_fail = grader.evaluate_answer(
            {"markers": {"T_cell": ["cd3d"], "B_cell": ["WRONG"]}}, cfg
        )
        assert res_fail.passed is False
        assert res_fail.metrics["celltypes_passing"] == 1

        for bad_ans in (
            None,
            {},
            {"genes": ""},
            {"genes": [""]},
            {"genes": ["   "]},
            {"genes": [123]},
        ):
            flat_cfg = {
                "canonical_markers": ["TP53"],
                "answer_field": "genes",
            }
            assert grader.evaluate_answer(bad_ans, flat_cfg).passed is False  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. MultipleChoiceGrader
# ---------------------------------------------------------------------------


class TestMultipleChoiceParity:
    def test_normalization_and_malformed_inputs(self) -> None:
        grader = MultipleChoiceGrader()
        assert grader.evaluate_answer({"answer": "  c  "}, {"correct_answer": "C"}).passed is True
        assert grader.evaluate_answer({"answer": 2.0}, {"correct_answer": 2}).passed is True
        assert grader.evaluate_answer({"answer": True}, {"correct_answer": "true"}).passed is False
        assert grader.evaluate_answer({"answer": False}, {"correct_answer": 0}).passed is False
        assert (
            "configuration_error"
            in grader.evaluate_answer({"answer": "TRUE"}, {"correct_answer": True}).metrics
        )
        assert (
            grader.evaluate_answer({"answer": "D"}, {"correct_answers": ["A", "B"]}).passed is False
        )
        for bad_ans in (
            None,
            {},
            {"answer": ""},
            {"answer": "   "},
            {"answer": None},
            {"answer": float("nan")},
            {"answer": ["A"]},
        ):
            assert (
                grader.evaluate_answer(bad_ans, {"correct_answer": "A"}).passed is False  # type: ignore[arg-type]
            )
        # Config requiring XOR of correct_answer / correct_answers
        assert (
            "configuration_error"
            in grader.evaluate_answer(
                {"answer": "A"}, {"correct_answer": "A", "correct_answers": ["A"]}
            ).metrics
        )
        assert "configuration_error" in grader.evaluate_answer({"answer": "A"}, {}).metrics


# ---------------------------------------------------------------------------
# 6. RankingGrader & SpearmanRankCorrelationGrader
# ---------------------------------------------------------------------------


class TestRankingParity:
    def test_spearman_exact_math_with_ties_and_baseline_strict_gt(self) -> None:
        grader = SpearmanRankCorrelationGrader()
        # Hand-computed average ranks:
        #   gt   = [1, 2, 2, 4]    -> ry = [1.0, 2.5, 2.5, 4.0], mean=2.5, var=4.5
        #   pred = [10, 20, 30, 30] -> rx = [1.0, 2.0, 3.5, 3.5], mean=2.5, var=4.5
        #   cov  = (-1.5)*(-1.5) + (-0.5)*(0) + (1.0)*(0) + (1.0)*(1.5) = 2.25 + 1.5 = 3.75
        #   rho  = 3.75 / 4.5 = 5/6
        gt = {"a": 1.0, "b": 2.0, "c": 2.0, "d": 4.0}
        pred = {"a": 10.0, "b": 20.0, "c": 30.0, "d": 30.0}
        expected_rho = 5.0 / 6.0

        # pass_threshold uses inclusive >=
        cfg_thr = {
            "ground_truth": gt,
            "answer_field": "preds",
            "scoring": {"metric": "spearman", "pass_threshold": expected_rho},
        }
        res_thr = grader.evaluate_answer({"preds": pred}, cfg_thr)
        assert res_thr.passed is True
        assert res_thr.metrics["spearman"] == pytest.approx(expected_rho, abs=1e-12)

        # baseline_predictions uses strict > (equal to baseline FAILS)
        cfg_base = {
            "ground_truth": gt,
            "baseline_predictions": pred,
            "answer_field": "preds",
            "scoring": {"metric": "spearman", "margin": 0.0, "continuous": True},
        }
        res_tie_base = grader.evaluate_answer({"preds": pred}, cfg_base)
        assert res_tie_base.passed is False
        assert res_tie_base.score == pytest.approx(expected_rho, abs=1e-12)

        # Strictly beating baseline passes
        better = {"a": 1.0, "b": 2.0, "c": 2.0, "d": 5.0}
        res_beat = grader.evaluate_answer({"preds": better}, cfg_base)
        assert res_beat.passed is True
        assert res_beat.metrics["spearman"] == pytest.approx(1.0)

    def test_recall_at_fraction_exact_tie_splitting_and_direction(self) -> None:
        grader = RankingGrader()
        # 5 items, top_fraction=0.4 -> k = ceil(0.4 * 5) = 2
        # gt higher top-2 = {d, e} (exact, no ties)
        # pred has d=10 (strictly in top-2), and {a, b, c, e} all tied at 5 (4 items share 1 slot -> prob 1/4 each)
        # Expected overlap = P(d)*1 + P(e)*1 = 1 + 1/4 = 5/4 -> recall@2 = (5/4)/2 = 5/8 = 0.625
        gt = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0}
        pred = {"a": 5.0, "b": 5.0, "c": 5.0, "d": 10.0, "e": 5.0}
        cfg = {
            "ground_truth": gt,
            "answer_field": "p",
            "scoring": {
                "metric": "recall_at_fraction",
                "top_fraction": 0.4,
                "direction": "higher",
                "pass_threshold": 0.625,
                "continuous": True,
            },
        }
        res = grader.evaluate_answer({"p": pred}, cfg)
        assert res.passed is True
        assert res.metrics["recall_at_fraction"] == pytest.approx(0.625)
        assert res.score == pytest.approx(0.625)

        # Lower direction: gt bottom-2 = {a, b}, pred bottom-2 = {a, b} -> recall=1.0
        cfg_low = {
            "ground_truth": gt,
            "answer_field": "p",
            "scoring": {
                "metric": "recall_at_fraction",
                "top_fraction": 0.4,
                "direction": "lower",
                "pass_threshold": 1.0,
            },
        }
        res_low = grader.evaluate_answer({"p": {"a": -5, "b": -4, "c": 0, "d": 1, "e": 2}}, cfg_low)
        assert res_low.passed is True
        assert res_low.metrics["recall_at_fraction"] == pytest.approx(1.0)

    def test_allow_extra_ids_malformed_and_config_errors(self) -> None:
        grader = SpearmanRankCorrelationGrader()
        gt = {"a": 1.0, "b": 2.0, "c": 3.0}
        cfg_strict = {
            "ground_truth": gt,
            "answer_field": "p",
            "allow_extra_ids": False,
            "scoring": {"pass_threshold": 0.5},
        }
        assert (
            grader.evaluate_answer({"p": {"a": 1, "b": 2, "c": 3, "extra": 4}}, cfg_strict).passed
            is False
        )
        cfg_extra = {**cfg_strict, "allow_extra_ids": True}
        res_extra = grader.evaluate_answer({"p": {"a": 1, "b": 2, "c": 3, "extra": 999}}, cfg_extra)
        assert res_extra.passed is True
        assert res_extra.metrics["n_ignored_extra_ids"] == 1

        # Constant predictions fail cleanly
        assert grader.evaluate_answer({"p": {"a": 5, "b": 5, "c": 5}}, cfg_strict).passed is False
        # Malformed non-finite / bool prediction values fail cleanly
        assert (
            grader.evaluate_answer({"p": {"a": 1, "b": float("nan"), "c": 3}}, cfg_strict).passed
            is False
        )
        assert (
            grader.evaluate_answer({"p": {"a": True, "b": 2, "c": 3}}, cfg_strict).passed is False
        )

        # Invalid recall_at_fraction config returns configuration_error instead of AssertionError
        bad_recall_cfgs = [
            {
                "ground_truth": gt,
                "scoring": {
                    "metric": "recall_at_fraction",
                    "top_fraction": 0.0,
                    "direction": "higher",
                },
            },
            {
                "ground_truth": gt,
                "scoring": {
                    "metric": "recall_at_fraction",
                    "top_fraction": 0.5,
                    "direction": "sideways",
                },
            },
            {
                "ground_truth": gt,
                "scoring": {"metric": "spearman", "pass_threshold": "bad"},
            },
            {
                "ground_truth": gt,
                "baseline_predictions": {"a": 1, "b": 1, "c": 1},
                "scoring": {"metric": "spearman"},
            },
        ]
        for bad_cfg in bad_recall_cfgs:
            res = RankingGrader().evaluate_answer(
                {"predictions": {"a": 1, "b": 2, "c": 3}}, bad_cfg
            )
            assert res.passed is False
            assert "configuration_error" in res.metrics


# ---------------------------------------------------------------------------
# 7. PredicateLeafGrader
# ---------------------------------------------------------------------------


class TestPredicateLeafParity:
    def test_boolean_and_quantifier_ops_non_vacuous(self) -> None:
        grader = PredicateLeafGrader()

        # Numeric string comparison in equals and in
        assert (
            grader.evaluate_answer(
                {"x": "42.0"},
                {"answer_field": "x", "role": "gate", "predicate": {"op": "equals", "arg": 42}},
            ).passed
            is True
        )
        assert (
            grader.evaluate_answer(
                {"x": "3.5"},
                {"answer_field": "x", "role": "gate", "predicate": {"op": "in", "args": [1, 3.5]}},
            ).passed
            is True
        )

        # unordered_set_eq
        assert (
            grader.evaluate_answer(
                {"s": ["b", "a"]},
                {
                    "answer_field": "s",
                    "role": "gate",
                    "predicate": {"op": "unordered_set_eq", "expected": ["a", "b"]},
                },
            ).passed
            is True
        )

        # every and none are non-vacuous: empty list fails both
        every_cfg = {
            "answer_field": None,
            "role": "gate",
            "predicate": {
                "op": "every",
                "path": "$.items[*].ok",
                "body": {"op": "equals", "arg": True},
            },
        }
        assert (
            grader.evaluate_answer({"items": [{"ok": True}, {"ok": True}]}, every_cfg).passed
            is True
        )
        assert (
            grader.evaluate_answer({"items": [{"ok": True}, {"ok": False}]}, every_cfg).passed
            is False
        )
        assert grader.evaluate_answer({"items": []}, every_cfg).passed is False

        none_cfg = {
            "answer_field": None,
            "role": "gate",
            "predicate": {
                "op": "none",
                "path": "$.items[*].bad",
                "body": {"op": "equals", "arg": True},
            },
        }
        assert grader.evaluate_answer({"items": [{"bad": False}]}, none_cfg).passed is True
        assert grader.evaluate_answer({"items": [{"bad": True}]}, none_cfg).passed is False
        assert grader.evaluate_answer({"items": []}, none_cfg).passed is False

    def test_scalar_partial_credit_binary_score_and_hard_fail(self) -> None:
        grader = PredicateLeafGrader()

        # F1: pred={A,B,C}, exp={A,B,D,E} -> tp=2, P=2/3, R=2/4 -> F1 = 2*(2/3)*(1/2)/(2/3+1/2) = 4/7
        f1_cfg = {
            "answer_field": "genes",
            "role": "gate",
            "threshold": 0.5,
            "predicate": {"op": "f1", "expected": ["A", "B", "D", "E"]},
        }
        res_f1 = grader.evaluate_answer({"genes": ["A", "B", "C"]}, f1_cfg)
        assert res_f1.passed is True
        assert res_f1.score == pytest.approx(4 / 7)

        # weighted_label with score_max = 3.0 and binary_score=False vs True
        wl_cfg = {
            "answer_field": "tier",
            "role": "gate",
            "threshold": 2.0,
            "predicate": {
                "op": "weighted_label",
                "table": {"gold": 3.0, "silver": 2.0, "bronze": 1.0},
                "default": 0.0,
            },
        }
        res_silver = grader.evaluate_answer({"tier": "silver"}, wl_cfg)
        assert res_silver.passed is True
        assert res_silver.score == 2.0
        assert res_silver.score_max == 3.0
        assert res_silver.normalized_score() == pytest.approx(2 / 3)

        res_bin = grader.evaluate_answer({"tier": "silver"}, {**wl_cfg, "binary_score": True})
        assert res_bin.passed is True
        assert res_bin.score == 3.0
        assert res_bin.normalized_score() == 1.0

        # Scalar hard_fail: triggered when score >= threshold
        hf_scalar = {
            "answer_field": "genes",
            "role": "hard_fail",
            "threshold": 0.5,
            "predicate": {"op": "jaccard", "possible_sets": [["TOXIC1", "TOXIC2"]]},
        }
        # Jaccard = 1/2 = 0.5 >= 0.5 -> triggered -> FAIL
        assert grader.evaluate_answer({"genes": ["TOXIC1"]}, hf_scalar).passed is False
        # Jaccard = 0.0 < 0.5 -> not triggered -> PASS
        assert grader.evaluate_answer({"genes": ["SAFE"]}, hf_scalar).passed is True
        # Missing field fails closed
        assert grader.evaluate_answer({}, hf_scalar).passed is False

    def test_malformed_answers_and_invalid_threshold_config(self) -> None:
        grader = PredicateLeafGrader()
        cfg = {
            "answer_field": "s",
            "role": "gate",
            "predicate": {"op": "f1", "expected": ["A"]},
        }
        # Unhashable element in list fails cleanly instead of raising TypeError
        assert grader.evaluate_answer({"s": [{"nested": 1}]}, cfg).passed is False
        # Non-dict answer fails cleanly
        assert grader.evaluate_answer("oops", cfg).passed is False  # type: ignore[arg-type]
        # Non-numeric / bool threshold returns configuration_error instead of crashing
        for bad_thr in ("bad", None, True, -0.1, 1.5):
            res = grader.evaluate_answer({"s": ["A"]}, {**cfg, "threshold": bad_thr})
            assert res.passed is False
            assert "configuration_error" in res.metrics


# ---------------------------------------------------------------------------
# 8. Composite Graders (all_of, average_of, any_of, dict_match)
# ---------------------------------------------------------------------------


class TestCompositeGradersParity:
    def test_all_of_hard_fail_veto_and_alias(self) -> None:
        grader = get_grader("composite")
        assert isinstance(grader, AllOfGrader)
        cfg = {
            "children": [
                {
                    "type": "numeric_tolerance",
                    "config": {"ground_truth": {"x": 1}, "tolerances": {}},
                },
                {
                    "type": "predicate_leaf",
                    "config": {
                        "name": "forbidden_claim",
                        "answer_field": "claim",
                        "role": "hard_fail",
                        "predicate": {"op": "equals", "arg": "forbidden"},
                    },
                },
            ]
        }
        assert grader.evaluate_answer({"x": 1, "claim": "safe"}, cfg).passed is True
        veto = grader.evaluate_answer({"x": 1, "claim": "forbidden"}, cfg)
        assert veto.passed is False
        assert veto.score == 0.0
        assert veto.metrics["hard_fail_triggered"] == ["forbidden_claim"]

    def test_average_of_weighted_points_pass_rules_and_hard_fail(self) -> None:
        grader = AverageOfGrader()
        children = [
            {
                "type": "numeric_tolerance",
                "points": 3.0,
                "config": {"ground_truth": {"a": 1}, "tolerances": {}},
            },
            {
                "type": "numeric_tolerance",
                "points": 1.0,
                "config": {"ground_truth": {"b": 2}, "tolerances": {}},
            },
            {
                "name": "no_veto",
                "answer_field": "danger",
                "role": "hard_fail",
                "predicate": {"op": "equals", "arg": True},
            },
        ]

        # Partial credit: a passes (3 pts), b fails (0 pts) -> 3/4 = 0.75
        res_all = grader.evaluate_answer(
            {"a": 1, "b": 99, "danger": False},
            {"pass_rule": "all", "children": children},
        )
        assert res_all.passed is False
        assert res_all.score == pytest.approx(0.75)

        # min_passing boundary: 1 of 2 passes
        res_min1 = grader.evaluate_answer(
            {"a": 1, "b": 99, "danger": False},
            {"pass_rule": "min_passing", "min_passing_children": 1, "children": children},
        )
        assert res_min1.passed is True
        assert res_min1.score == pytest.approx(0.75)

        # score_threshold uses RAW total_score (3.0 >= 3.0 passes, 3.0 < 3.5 fails)
        assert (
            grader.evaluate_answer(
                {"a": 1, "b": 99, "danger": False},
                {"pass_rule": "score_threshold", "score_threshold": 3.0, "children": children},
            ).passed
            is True
        )
        assert (
            grader.evaluate_answer(
                {"a": 1, "b": 99, "danger": False},
                {"pass_rule": "score_threshold", "score_threshold": 3.5, "children": children},
            ).passed
            is False
        )

        # Regression: a 0.5-point child with raw score_threshold=0.8 MUST FAIL
        # (even though normalized score is 0.5/0.5 = 1.0 >= 0.8)
        small_pts_cfg = {
            "pass_rule": "score_threshold",
            "score_threshold": 0.8,
            "children": [
                {
                    "type": "numeric_tolerance",
                    "points": 0.5,
                    "config": {"ground_truth": {"a": 1}, "tolerances": {}},
                }
            ],
        }
        res_small = grader.evaluate_answer({"a": 1}, small_pts_cfg)
        assert res_small.passed is False
        assert res_small.score == 1.0

        # hard_fail zeroes score and vetoes pass even when all scoring children pass
        veto = grader.evaluate_answer(
            {"a": 1, "b": 2, "danger": True},
            {"pass_rule": "all", "children": children},
        )
        assert veto.passed is False
        assert veto.score == 0.0
        assert veto.metrics["hard_fail_triggered"] == ["no_veto"]

        # Invalid min_passing_children (bool / non-positive) fails closed
        for bad_min in (True, 0, -1):
            res_bad = grader.evaluate_answer(
                {"a": 1, "b": 2, "danger": False},
                {"pass_rule": "min_passing", "min_passing_children": bad_min, "children": children},
            )
            assert res_bad.passed is False
            assert "configuration_error" in res_bad.metrics

    def test_any_of_disjunction_partial_credit_and_hard_fail_veto(self) -> None:
        grader = AnyOfGrader()
        cfg = {
            "children": [
                {
                    "type": "numeric_tolerance",
                    "config": {"ground_truth": {"x": 1, "y": 2}, "tolerances": {}},
                },
                {
                    "type": "numeric_tolerance",
                    "config": {"ground_truth": {"z": 3}, "tolerances": {}},
                },
                {
                    "name": "ban",
                    "answer_field": "flag",
                    "role": "hard_fail",
                    "predicate": {"op": "equals", "arg": "BAD"},
                },
            ]
        }
        # All scoring fail, hard_fail NOT triggered -> MUST FAIL (best partial credit = 0.5)
        partial = grader.evaluate_answer({"x": 1, "y": 99, "z": 99, "flag": "OK"}, cfg)
        assert partial.passed is False
        assert partial.score == pytest.approx(0.5)

        # Second scoring child passes, hard_fail NOT triggered -> PASS
        ok = grader.evaluate_answer({"x": 99, "y": 99, "z": 3, "flag": "OK"}, cfg)
        assert ok.passed is True
        assert ok.score == 1.0

        # Second scoring child passes, hard_fail TRIGGERED -> VETO (FAIL, score 0.0)
        veto = grader.evaluate_answer({"x": 99, "y": 99, "z": 3, "flag": "BAD"}, cfg)
        assert veto.passed is False
        assert veto.score == 0.0
        assert veto.metrics["hard_fail_triggered"] == ["ban"]

        # Misconfigured child fails closed even if sibling passes
        bad_cfg = {
            "children": [
                {
                    "type": "numeric_tolerance",
                    "config": {"ground_truth": {"z": 3}, "tolerances": {}},
                },
                {"type": "nonexistent_grader", "config": {}},
            ]
        }
        res_bad = grader.evaluate_answer({"z": 3}, bad_cfg)
        assert res_bad.passed is False
        assert res_bad.score == 0.0

    def test_dict_match_partial_credit_rules_hard_fail_and_malformed(self) -> None:
        grader = DictMatchGrader()
        cfg = {
            "answer_field": "entries",
            "per_entry_rule": "gates_all_pass",
            "ground_truth": {
                "K1": {
                    "fields": {
                        "call": {"role": "gate", "predicate": {"op": "equals", "arg": "pos"}},
                        "bonus": {
                            "role": "additive",
                            "predicate": {"op": "equals", "arg": "exact"},
                        },
                    }
                },
                "K2": {
                    "fields": {
                        "call": {"role": "gate", "predicate": {"op": "equals", "arg": "neg"}},
                        "veto": {
                            "role": "hard_fail",
                            "predicate": {"op": "equals", "arg": "unsafe"},
                        },
                    }
                },
            },
        }
        # Gates pass, additive bonus misses -> gates_all_pass PASSES with 2/3 partial credit
        res_gates = grader.evaluate_answer(
            {
                "entries": {
                    "K1": {"call": "pos", "bonus": "other"},
                    "K2": {"call": "neg", "veto": "ok"},
                }
            },
            cfg,
        )
        assert res_gates.passed is True
        assert res_gates.score == pytest.approx(2 / 3)

        # Under all_pass, missing additive boolean fails the entry
        res_all = grader.evaluate_answer(
            {
                "entries": {
                    "K1": {"call": "pos", "bonus": "other"},
                    "K2": {"call": "neg", "veto": "ok"},
                }
            },
            {**cfg, "per_entry_rule": "all_pass"},
        )
        assert res_all.passed is False
        assert res_all.score == pytest.approx(2 / 3)

        # Hard fail on K2.veto zeroes score and fails
        res_veto = grader.evaluate_answer(
            {
                "entries": {
                    "K1": {"call": "pos", "bonus": "exact"},
                    "K2": {"call": "neg", "veto": "unsafe"},
                }
            },
            cfg,
        )
        assert res_veto.passed is False
        assert res_veto.score == 0.0
        assert res_veto.metrics["hard_fail_triggered"] == ["K2.veto"]

        # Malformed non-dict answer fails cleanly without AttributeError
        assert grader.evaluate_answer("not-a-dict", cfg).passed is False  # type: ignore[arg-type]
        assert grader.evaluate_answer({"entries": []}, cfg).passed is False


# ---------------------------------------------------------------------------
# 9. Multi-grader evaluate_task_graders
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluate_task_graders_weighted_and_pass_rules() -> None:
    graders = [
        {
            "type": "numeric_tolerance",
            "points": 3.0,
            "config": {"ground_truth": {"a": 1}, "tolerances": {}},
        },
        {
            "type": "numeric_tolerance",
            "points": 1.0,
            "config": {"ground_truth": {"b": 2}, "tolerances": {}},
        },
    ]
    res_all = await evaluate_task_graders(
        {"a": 1, "b": 99}, graders=graders, scoring={"pass_rule": "all"}
    )
    assert res_all.passed is False
    assert res_all.score == pytest.approx(0.75)

    res_thr = await evaluate_task_graders(
        {"a": 1, "b": 99},
        graders=graders,
        scoring={"pass_rule": "score_threshold", "score_threshold": 0.75},
    )
    assert res_thr.passed is True
    assert res_thr.score == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 10. Independent spot checks against real benchmark task JSONs (no build_gold_answer)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_task_viralstibench_numeric_range_boundaries() -> None:
    task = json.loads(
        (TASKS_DIR / "viralstibench" / "eval-238497.json").read_text(encoding="utf-8")
    )
    # Independent check: open interval (355.5, 356.5)
    pass_res = await evaluate_task_graders(
        {"first_day": 356},
        grader=task.get("grader"),
        graders=task.get("graders"),
        scoring=task.get("scoring"),
    )
    assert pass_res.passed is True
    for edge in (355.5, 356.5, "not-a-num"):
        edge_res = await evaluate_task_graders(
            {"first_day": edge},
            grader=task.get("grader"),
            graders=task.get("graders"),
            scoring=task.get("scoring"),
        )
        assert edge_res.passed is False


@pytest.mark.asyncio
async def test_real_task_biosecbench_marker_gene_boundaries() -> None:
    task = json.loads(
        (
            TASKS_DIR
            / "biosecbench_optimization_protein"
            / "binding_domain_structural_selectivity.json"
        ).read_text(encoding="utf-8")
    )
    # expected_count=10, precision_at_k >= 0.899 -> 9/10 passes, 8/10 fails, duplicates fail
    grader_spec = task["graders"][0]
    canonical = grader_spec["config"]["canonical_markers"]
    nine_of_ten = [*canonical[:9], "FAKE_VARIANT"]
    eight_of_ten = [*canonical[:8], "FAKE_1", "FAKE_2"]
    duped_ten = [canonical[0], canonical[0], *canonical[1:9]]

    assert (
        await evaluate_task_graders({"selective_picks": nine_of_ten}, grader=grader_spec)
    ).passed is True
    assert (
        await evaluate_task_graders({"selective_picks": eight_of_ten}, grader=grader_spec)
    ).passed is False
    assert (
        await evaluate_task_graders({"selective_picks": duped_ten}, grader=grader_spec)
    ).passed is False


@pytest.mark.asyncio
async def test_real_task_oligodesignbench_spearman_baseline_boundary() -> None:
    task = json.loads(
        (TASKS_DIR / "oligodesignbench" / "eval-260879.json").read_text(encoding="utf-8")
    )
    cfg = task["grader"]["config"]
    baseline = cfg["baseline_predictions"]
    gt = cfg["ground_truth"]
    required_total = int(cfg.get("required_total_count", len(gt)))

    def _pad_to_required(preds: dict[str, float]) -> dict[str, float]:
        out = dict(preds)
        idx = 1
        while len(out) < required_total:
            cid = f"C{idx:04d}"
            if cid not in out:
                out[cid] = 0.0
            idx += 1
        return out

    # Matching baseline exactly must FAIL (strict > baseline)
    tie_res = await evaluate_task_graders(
        {"predicted_knockdown": _pad_to_required(baseline)}, grader=task["grader"]
    )
    assert tie_res.passed is False
    assert math.isfinite(tie_res.metrics["spearman"])

    # Monotone transform of ground truth + 1448 decoy/extra ids passes (allow_extra_ids=True)
    beating = _pad_to_required({k: float(v) * 2.0 + 1.0 for k, v in gt.items()})
    beat_res = await evaluate_task_graders({"predicted_knockdown": beating}, grader=task["grader"])
    assert beat_res.passed is True
    assert beat_res.metrics["spearman"] == pytest.approx(1.0)
    assert beat_res.metrics["n_ignored_extra_ids"] == (required_total - len(gt))


@pytest.mark.asyncio
async def test_real_task_cvdbench_average_of_raw_score_threshold() -> None:
    task = json.loads((TASKS_DIR / "cvdbench" / "eval-258569.json").read_text(encoding="utf-8"))
    # graders[1] is average_of with 4 children of 2.25 pts each, score_threshold=6.75 (3 of 4 pass)
    det_grader = task["graders"][1]
    three_of_four = {
        "step_0": {
            "q_edv4_a": 100.1,
            "q_esv4_a": 85.0,
            "q_ef4_a": 15.1,
            "q_edv4_b": 106.6,
            "q_esv4_b": 45.9,
            "q_ef4_b": 57.0,
            "q_edv4_c": 89.0,
            "q_esv4_c": 68.3,
            "q_ef4_c": 23.3,
            "q_edv4_d": 0.0,
        },
        "step_1": {
            "q_edv_a": 117.0,
            "q_esv_a": 82.1,
            "q_ef_a": 29.8,
            "q_edv_b": 119.8,
            "q_esv_b": 47.1,
            "q_ef_b": 60.7,
            "q_edv_c": 100.1,
            "q_esv_c": 61.7,
            "q_ef_c": 38.4,
        },
        "step_2": {
            "q_eff_a": 29.8,
            "p_size_a": "Normal",
            "p_func_a": "Reduced",
            "q_eff_b": 60.7,
            "p_size_b": "Normal",
            "p_func_b": "Normal",
            "q_eff_c": 23.3,
            "p_size_c": "Normal",
            "p_func_c": "Reduced",
            "p_size_d": "WRONG",
            "p_func_d": "WRONG",
        },
    }
    res_3 = await evaluate_task_graders(three_of_four, grader=det_grader)
    assert res_3.passed is True
    assert res_3.score == pytest.approx(0.75)

    two_of_four = {
        **three_of_four,
        "step_2": {
            **three_of_four["step_2"],
            "p_size_c": "WRONG",
        },
    }
    res_2 = await evaluate_task_graders(two_of_four, grader=det_grader)
    assert res_2.passed is False
    assert res_2.score == pytest.approx(0.5)
