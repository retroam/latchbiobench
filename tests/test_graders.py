"""Unit tests for all LatchBioBench deterministic graders."""

from __future__ import annotations

import errno
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai.scorer import INCORRECT
from inspect_ai.util import Store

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
    evaluate_task_graders,
    get_grader,
)
from latchbiobench.scorer import latchbiobench_scorer

TASKS_DIR = Path(__file__).resolve().parents[1] / "src" / "latchbiobench" / "data" / "tasks"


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


def test_numeric_graders_reject_booleans() -> None:
    tol = NumericToleranceGrader()
    tol_cfg = {
        "ground_truth": {"x": 0, "y": 1},
        "tolerances": {
            "x": {"type": "absolute", "value": 1},
            "y": {"type": "absolute", "value": 1},
        },
    }
    assert tol.evaluate_answer({"x": 0, "y": 1}, tol_cfg).passed is True
    assert tol.evaluate_answer({"x": False, "y": 1}, tol_cfg).passed is False
    assert tol.evaluate_answer({"x": 0, "y": True}, tol_cfg).passed is False
    assert tol.evaluate_answer({"x": False, "y": True}, tol_cfg).passed is False

    rng = NumericRangeGrader()
    rng_cfg = {
        "ground_truth": {"x": 0.0},
        "ranges": {"x": {"min": -1.0, "max": 1.0}},
    }
    assert rng.evaluate_answer({"x": 0.0}, rng_cfg).passed is True
    assert rng.evaluate_answer({"x": False}, rng_cfg).passed is False
    assert rng.evaluate_answer({"x": True}, rng_cfg).passed is False


@pytest.mark.asyncio
async def test_dr01_rejects_boolean_false_shortcut() -> None:
    task = json.loads(
        (TASKS_DIR / "spatialbench" / "DR01_batch_confounded_clustering.json").read_text(
            encoding="utf-8"
        )
    )
    res = await evaluate_task_graders(
        {"n_hvgs": False, "n_dominated_clusters": False}, grader=task["grader"]
    )
    assert res.passed is False


def test_predicate_rejects_bool_in_numeric_comparisons() -> None:
    grader = PredicateLeafGrader()
    eq_zero = {"answer_field": "x", "role": "gate", "predicate": {"op": "equals", "arg": 0}}
    in_nums = {"answer_field": "x", "role": "gate", "predicate": {"op": "in", "args": [0, 1]}}
    eq_false = {"answer_field": "x", "role": "gate", "predicate": {"op": "equals", "arg": False}}

    assert grader.evaluate_answer({"x": 0}, eq_zero).passed is True
    assert grader.evaluate_answer({"x": False}, eq_zero).passed is False
    assert grader.evaluate_answer({"x": True}, in_nums).passed is False
    assert grader.evaluate_answer({"x": False}, in_nums).passed is False
    assert grader.evaluate_answer({"x": 0}, eq_false).passed is False
    assert grader.evaluate_answer({"x": False}, eq_false).passed is True


@pytest.mark.asyncio
async def test_hard_fail_case_insensitive_and_non_list_any_cannot_evade() -> None:
    # Real task proteomicsbench_bottom_up__eval-243826: lowercase "k126" must trigger hard_fail
    task = json.loads(
        (TASKS_DIR / "proteomicsbench_bottom_up" / "eval-243826.json").read_text(encoding="utf-8")
    )
    aos_grader = task["graders"][2]
    assert (
        await evaluate_task_graders(
            {"GRMZM2G067225_P01": ["K245", "K252", "K301", "K320"]}, grader=aos_grader
        )
    ).passed is True
    for bad_site in ("K126", "k126", " k126 "):
        res = await evaluate_task_graders(
            {"GRMZM2G067225_P01": ["K245", "K252", "K301", "K320", bad_site]},
            grader=aos_grader,
        )
        assert res.passed is False, f"{bad_site!r} must trigger hard_fail"
        assert res.score == 0.0
        assert res.metrics["hard_fail_triggered"]

    # hard_fail `in` is also case-insensitive
    grader = PredicateLeafGrader()
    hf_in = {
        "answer_field": "site",
        "role": "hard_fail",
        "predicate": {"op": "in", "args": ["K126", "K539"]},
    }
    assert grader.evaluate_answer({"site": "k126"}, hf_in).passed is False
    assert grader.evaluate_answer({"site": "K245"}, hf_in).passed is True

    # Non-list scalar input to op="any" path="$[*]" must NOT evade hard_fail
    hf_any = {
        "answer_field": "sites",
        "role": "hard_fail",
        "predicate": {"op": "any", "path": "$[*]", "body": {"op": "equals", "arg": "K126"}},
    }
    assert grader.evaluate_answer({"sites": ["K245"]}, hf_any).passed is True
    assert grader.evaluate_answer({"sites": ["k126"]}, hf_any).passed is False
    for non_list in ("K126", "k126", "K245", 123, None, {"a": "K126"}):
        res_bad = grader.evaluate_answer({"sites": non_list}, hf_any)
        assert res_bad.passed is False, f"non-list {non_list!r} must fail hard_fail"
        assert res_bad.score == 0.0


def test_marker_gene_per_celltype_enforces_precision() -> None:
    grader = MarkerGenePrecisionRecallGrader()
    cfg = {
        "canonical_markers": {"T_cell": ["CD3D", "CD3E"]},
        "answer_field": "markers",
        "scoring": {"pass_thresholds": {"min_recall_per_celltype": 0.5}},
    }
    # 1 canonical + 5,000 fake genes achieves 0.5 recall but ~0.0002 precision -> MUST FAIL
    shotgun = ["CD3D", *(f"FAKE_{i}" for i in range(5000))]
    res_shotgun = grader.evaluate_answer({"markers": {"T_cell": shotgun}}, cfg)
    assert res_shotgun.passed is False
    assert res_shotgun.score == 0.0
    assert res_shotgun.metrics["per_celltype"]["T_cell"]["precision_pass"] is False

    # 1 canonical + 1 fake gene -> 0.5 precision, 0.5 recall -> passes default 0.5 threshold
    res_clean = grader.evaluate_answer({"markers": {"T_cell": ["CD3D", "EXTRA"]}}, cfg)
    assert res_clean.passed is True

    # Explicit min_precision_per_celltype = 0.8 rejects 0.5 precision
    strict_cfg = {
        "canonical_markers": {"T_cell": ["CD3D", "CD3E"]},
        "answer_field": "markers",
        "scoring": {
            "pass_thresholds": {
                "min_recall_per_celltype": 0.5,
                "min_precision_per_celltype": 0.8,
            }
        },
    }
    assert (
        grader.evaluate_answer({"markers": {"T_cell": ["CD3D", "EXTRA"]}}, strict_cfg).passed
        is False
    )
    assert (
        grader.evaluate_answer({"markers": {"T_cell": ["CD3D", "CD3E"]}}, strict_cfg).passed is True
    )


def test_additive_scalar_leaf_zero_score_does_not_pass_any_of_or_average_of() -> None:
    additive_f1_child = {
        "name": "gene_f1",
        "answer_field": "genes",
        "role": "additive",
        "predicate": {"op": "f1", "expected": ["TP53", "BRCA1"]},
    }
    any_of = AnyOfGrader()
    res_any_wrong = any_of.evaluate_answer({"genes": ["WRONG"]}, {"children": [additive_f1_child]})
    assert res_any_wrong.passed is False
    assert res_any_wrong.score == 0.0

    res_any_exact = any_of.evaluate_answer(
        {"genes": ["TP53", "BRCA1"]}, {"children": [additive_f1_child]}
    )
    assert res_any_exact.passed is True
    assert res_any_exact.score == 1.0

    avg_of = AverageOfGrader()
    res_avg_all_wrong = avg_of.evaluate_answer(
        {"genes": ["WRONG"]},
        {"pass_rule": "all", "children": [additive_f1_child]},
    )
    assert res_avg_all_wrong.passed is False
    assert res_avg_all_wrong.score == 0.0

    res_avg_min_wrong = avg_of.evaluate_answer(
        {"genes": ["WRONG"]},
        {"pass_rule": "min_passing", "min_passing_children": 1, "children": [additive_f1_child]},
    )
    assert res_avg_min_wrong.passed is False

    res_avg_partial_thr = avg_of.evaluate_answer(
        {"genes": ["TP53"]},
        {"pass_rule": "score_threshold", "score_threshold": 0.5, "children": [additive_f1_child]},
    )
    assert res_avg_partial_thr.passed is True
    assert res_avg_partial_thr.score == pytest.approx(2 / 3)


def test_multiple_choice_rejects_booleans() -> None:
    grader = MultipleChoiceGrader()
    assert grader.evaluate_answer({"answer": True}, {"correct_answer": "TRUE"}).passed is False
    assert grader.evaluate_answer({"answer": False}, {"correct_answer": "FALSE"}).passed is False
    assert grader.evaluate_answer({"answer": False}, {"correct_answer": 0}).passed is False
    assert grader.evaluate_answer({"answer": True}, {"correct_answer": 1}).passed is False
    assert (
        "configuration_error"
        in grader.evaluate_answer({"answer": "A"}, {"correct_answer": False}).metrics
    )


def _make_scorer_state(metadata: dict[str, object]) -> MagicMock:
    state = MagicMock()
    state.messages = []
    state.metadata = metadata
    state.store = Store()
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        IsADirectoryError("eval_answer.json is a directory"),
        PermissionError("chmod 000 eval_answer.json"),
        NotADirectoryError("parent is not a directory"),
        OSError(errno.EISDIR, "Is a directory"),
        OSError(errno.EACCES, "Permission denied"),
        OSError(errno.ENOTDIR, "Not a directory"),
        OSError(errno.ENOENT, "No such file or directory"),
        UnicodeDecodeError("utf-8", b"\xff\xfe", 0, 1, "invalid start byte"),
    ],
)
@patch("latchbiobench.scorer.sandbox")
async def test_scorer_handles_agent_file_errors_as_incorrect(
    mock_sbx_fn: MagicMock,
    exc: Exception,
) -> None:
    """Agent-caused filesystem errors (mkdir/chmod/binary garbage) must return INCORRECT."""
    sbx = MagicMock()
    sbx.read_file = AsyncMock(side_effect=exc)
    mock_sbx_fn.return_value = sbx

    score_fn = latchbiobench_scorer()
    res = await score_fn(_make_scorer_state({"answer_file": "eval_answer.json"}), MagicMock())
    assert res is not None
    assert res.value == INCORRECT
    assert res.metadata is not None
    assert res.metadata["error"] == "missing_answer_json"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        OSError(errno.EIO, "sandbox transport I/O error"),
        TimeoutError("sandbox read timed out"),
    ],
)
@patch("latchbiobench.scorer.sandbox")
async def test_scorer_propagates_unexpected_sandbox_transport_errors(
    mock_sbx_fn: MagicMock,
    exc: Exception,
) -> None:
    sbx = MagicMock()
    sbx.read_file = AsyncMock(side_effect=exc)
    mock_sbx_fn.return_value = sbx

    score_fn = latchbiobench_scorer()
    with pytest.raises(type(exc)):
        await score_fn(_make_scorer_state({"answer_file": "eval_answer.json"}), MagicMock())


@pytest.mark.asyncio
@patch("latchbiobench.scorer.sandbox")
async def test_scorer_propagates_missing_grader_metadata_and_invalid_config(
    mock_sbx_fn: MagicMock,
) -> None:
    sbx = MagicMock()
    sbx.read_file = AsyncMock(return_value='{"x": 1}')
    mock_sbx_fn.return_value = sbx

    score_fn = latchbiobench_scorer()
    with pytest.raises(ValueError, match="missing grader metadata"):
        await score_fn(_make_scorer_state({"answer_file": "eval_answer.json"}), MagicMock())

    with pytest.raises(ValueError, match="Unknown grader type"):
        await score_fn(
            _make_scorer_state(
                {
                    "answer_file": "eval_answer.json",
                    "grader": {"type": "nonexistent_grader", "config": {}},
                }
            ),
            MagicMock(),
        )
