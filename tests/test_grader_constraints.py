"""Regression tests for P0 grader constraints, composite rubric auditing, and Scout regexes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from inspect_ai.model import ModelOutput, ModelUsage, get_model

from latchbiobench.graders import evaluate_grader_spec
from latchbiobench.latchbiobench import build_gold_answer

TASKS_DIR = Path(__file__).resolve().parents[1] / "src" / "latchbiobench" / "data" / "tasks"


def _load_task(rel_path: str) -> dict:
    return json.loads((TASKS_DIR / rel_path).read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_prism_v10_enforces_exact_10_unique_candidates() -> None:
    task = _load_task("txbench_pp/PRISM_V10_C_primary_hit_triage.json")
    grader = task["grader"]
    gt_labels = grader["config"]["children"][0]["config"]["ground_truth_labels"]

    # 8 labels: would score 8/16 = 0.50 Jaccard without expected_count=10
    res_8 = await evaluate_grader_spec(
        {"advancing_broad_ids": gt_labels[:8], "n_candidates": 10}, grader
    )
    assert not res_8.passed

    # 16 labels: would score 1.00 Jaccard without expected_count=10
    res_16 = await evaluate_grader_spec(
        {"advancing_broad_ids": gt_labels[:16], "n_candidates": 10}, grader
    )
    assert not res_16.passed

    # 10 items with a duplicate: fails uniqueness
    res_dup = await evaluate_grader_spec(
        {"advancing_broad_ids": [*gt_labels[:9], gt_labels[0]], "n_candidates": 10}, grader
    )
    assert not res_dup.passed

    # Exactly 10 unique labels from the accepted pool: passes
    gold = build_gold_answer(grader=grader)
    assert len(gold["advancing_broad_ids"]) == 10
    res_ok = await evaluate_grader_spec(gold, grader)
    assert res_ok.passed


@pytest.mark.asyncio
async def test_dma_02_enforces_disjoint_dep_gene_lists() -> None:
    task = _load_task("txbench_pp/DMA_02_mechanism_sign.json")
    grader = task["grader"]
    gold = build_gold_answer(grader=grader)
    assert (await evaluate_grader_spec(gold, grader)).passed

    # Inject a single overlapping gene (still >= 0.90 precision/recall on both lists!)
    overlapping = {
        "addiction_dep_genes": [
            *gold["addiction_dep_genes"],
            gold["synthetic_lethal_dep_genes"][0],
        ],
        "synthetic_lethal_dep_genes": list(gold["synthetic_lethal_dep_genes"]),
    }
    res_overlap = await evaluate_grader_spec(overlapping, grader)
    assert not res_overlap.passed
    assert "disjoint_violations" in res_overlap.metrics


@pytest.mark.asyncio
async def test_dr01_rejects_negative_and_non_integer_counts() -> None:
    task = _load_task("spatialbench/DR01_batch_confounded_clustering.json")
    grader = task["grader"]

    assert not (
        await evaluate_grader_spec({"n_hvgs": -100, "n_dominated_clusters": 2}, grader)
    ).passed
    assert not (
        await evaluate_grader_spec({"n_hvgs": 2000, "n_dominated_clusters": -1}, grader)
    ).passed
    assert not (
        await evaluate_grader_spec({"n_hvgs": 2000.5, "n_dominated_clusters": 2}, grader)
    ).passed
    assert (await evaluate_grader_spec({"n_hvgs": 2000, "n_dominated_clusters": 2}, grader)).passed


@pytest.mark.asyncio
async def test_oligodesignbench_requires_all_1828_predictions() -> None:
    task = _load_task("oligodesignbench/eval-260879.json")
    grader = task["grader"]
    gt_only = dict(grader["config"]["ground_truth"])
    assert len(gt_only) == 380

    # Submitting only the 380 hidden reference IDs must fail
    res_partial = await evaluate_grader_spec({"predicted_knockdown": gt_only}, grader)
    assert not res_partial.passed

    # Submitting 1828 IDs with an invalid value in an extra ID must fail
    gold = build_gold_answer(grader=grader)
    assert len(gold["predicted_knockdown"]) == 1828
    assert (await evaluate_grader_spec(gold, grader)).passed

    bad_extra = dict(gold["predicted_knockdown"])
    extra_key = next(k for k in bad_extra if k not in gt_only)
    bad_extra[extra_key] = float("nan")
    assert not (await evaluate_grader_spec({"predicted_knockdown": bad_extra}, grader)).passed


@pytest.mark.asyncio
async def test_composite_preserves_nested_rubric_criterion_verdicts() -> None:
    spec = {
        "type": "average_of",
        "config": {
            "pass_rule": "all",
            "children": [
                {
                    "type": "rubric",
                    "name": "explanation_rubric",
                    "config": {
                        "answer_field": "reason",
                        "passing_reward_threshold": 0.9,
                        "criteria": [
                            {"description": "States main finding.", "score_delta": 1.0},
                        ],
                    },
                }
            ],
        },
    }
    out = ModelOutput.from_content(model="mockllm/model", content="Looks solid.\nVERDICT: YES")
    out.usage = ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    judge = get_model("mockllm/model", custom_outputs=[out])
    res = await evaluate_grader_spec({"reason": "Main finding."}, spec, judge_model=judge)
    assert res.passed
    children_metrics = res.metrics["children_metrics"]
    sub_metrics = children_metrics["explanation_rubric"]["sub_metrics"]
    assert len(sub_metrics["criteria_results"]) == 1
    assert sub_metrics["criteria_results"][0]["met"] is True
    assert "VERDICT: YES" in sub_metrics["criteria_results"][0]["justification"]


def test_zero_tolerance_regex_does_not_match_nonzero_decimals() -> None:
    pattern = re.compile(r"tolerance:\s*0(?:\.0+)?(?=[,)\s]|$)")
    assert pattern.search("error: 8.0, tolerance: 0.0)") is not None
    assert pattern.search("error: 1.0, tolerance: 0)") is not None
    assert pattern.search("error: 0.46, tolerance: 0.06)") is None
    assert pattern.search("error: 0.2, tolerance: 0.01)") is None
    assert pattern.search("error: 0.2, tolerance: 0.055)") is None
