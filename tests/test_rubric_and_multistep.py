"""Tests for Inspect model-graded rubric tasks and multistep orchestration."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput, get_model
from inspect_ai.solver import Generate, TaskState

from latchbiobench import build_gold_answer, load_latchbiobench_dataset
from latchbiobench.graders import evaluate_task_graders
from latchbiobench.graders.rubric import evaluate_rubric
from latchbiobench.multistep import multistep_aware_solver, setup_sample_data


def _mock_judge(verdict: str, count: int = 200):
    outputs = [
        ModelOutput.from_content(
            model="mockllm/model",
            content=f"Criterion checked carefully.\nVERDICT: {verdict}",
        )
        for _ in range(count)
    ]
    return get_model("mockllm/model", custom_outputs=outputs)


@pytest.mark.asyncio
async def test_rubric_positive_and_negative_deltas() -> None:
    config = {
        "answer_field": "reason",
        "passing_reward_threshold": 0.9,
        "criteria": [
            {"description": "States main finding.", "score_delta": 0.5},
            {"description": "Compares same age.", "score_delta": 0.5},
            {"description": "Contradicts finding.", "score_delta": -0.5},
        ],
    }
    # Positive criteria YES, negative criterion NO -> 1.0/1.0 = 1.0 >= 0.9 -> PASS
    mixed_outputs = [
        ModelOutput.from_content("mockllm/model", "Met.\nVERDICT: YES"),
        ModelOutput.from_content("mockllm/model", "Met.\nVERDICT: YES"),
        ModelOutput.from_content("mockllm/model", "Not triggered.\nVERDICT: NO"),
    ]
    model = get_model("mockllm/model", custom_outputs=mixed_outputs)
    res = await evaluate_rubric({"reason": "Detailed correct answer"}, config, judge_model=model)
    assert res.passed is True
    assert res.score == 1.0

    # All NO -> 0.0 -> FAIL
    res_fail = await evaluate_rubric(
        {"reason": "Wrong"}, config, judge_model=_mock_judge("NO", count=10)
    )
    assert res_fail.passed is False
    assert res_fail.score == 0.0


@pytest.mark.asyncio
async def test_all_7_rubric_tasks_grade_cleanly_with_mock_judge() -> None:
    dataset = load_latchbiobench_dataset(shuffle=False)
    rubric_samples = [s for s in dataset if s.metadata and s.metadata["uses_rubric"]]
    assert len(rubric_samples) == 7

    for sample in rubric_samples:
        assert sample.metadata is not None
        grader = sample.metadata.get("grader")
        graders = sample.metadata.get("graders")
        scoring = sample.metadata.get("scoring")
        gold = build_gold_answer(grader=grader, graders=graders)

        # Build judge outputs that say YES to positive criteria and NO to negative penalty criteria
        verdicts: list[str] = []

        def _collect_verdicts(obj: object, acc: list[str]) -> None:
            if isinstance(obj, dict):
                if obj.get("type") == "rubric":
                    for crit in obj.get("config", {}).get("criteria", []):
                        delta = float(crit.get("score_delta", 1.0))
                        acc.append("YES" if delta > 0 else "NO")
                for v in obj.values():
                    _collect_verdicts(v, acc)
            elif isinstance(obj, list):
                for v in obj:
                    _collect_verdicts(v, acc)

        _collect_verdicts(grader, verdicts)
        _collect_verdicts(graders, verdicts)
        assert verdicts, f"Expected rubric criteria in {sample.id}"

        judge = get_model(
            "mockllm/model",
            custom_outputs=[
                ModelOutput.from_content("mockllm/model", f"Checked.\nVERDICT: {v}")
                for v in verdicts
            ],
        )
        res_pass = await evaluate_task_graders(
            gold,
            grader=grader,
            graders=graders,
            scoring=scoring,
            judge_model=judge,
        )
        assert res_pass.passed is True, (
            f"Expected PASS on rubric task {sample.id}, got:\n{res_pass.reasoning}"
        )

        res_fail = await evaluate_task_graders(
            {},
            grader=grader,
            graders=graders,
            scoring=scoring,
            judge_model=_mock_judge("NO", count=len(verdicts) + 5),
        )
        assert res_fail.passed is False, f"Expected FAIL for empty answer on {sample.id}"


@pytest.mark.asyncio
async def test_multistep_solver_releases_data_per_step_and_advances() -> None:
    steps = [
        {
            "index": 0,
            "name": "step_0",
            "instruction": "Step 0 prompt",
            "data_files": [
                {"source": "github_raw", "url": "https://example.com/a.csv", "target_path": "/workspace/data/a.csv"}
            ],
        },
        {
            "index": 1,
            "name": "step_1",
            "instruction": "Step 1 prompt",
            "data_files": [
                {"source": "github_raw", "url": "https://example.com/b.csv", "target_path": "/workspace/data/b.csv"}
            ],
        },
    ]

    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="cvdbench__test",
        epoch=1,
        input="Step 0 prompt",
        messages=[ChatMessageUser(content="Step 0 prompt")],
        metadata={
            "is_multistep": True,
            "multistep_config": {"answer_fields": ["report"], "steps": 2},
            "steps": steps,
        },
    )

    mock_sbx = MagicMock()
    mock_sbx.exec = AsyncMock(return_value=MagicMock(success=True, stderr=""))
    mock_sbx.write_file = AsyncMock()

    step_calls: list[int] = []

    async def fake_step_solver(s: TaskState, _gen: Generate) -> TaskState:
        step_calls.append(len(s.messages))
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=mock_sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock) as mock_prov,
    ):
        setup_fn = setup_sample_data()
        await setup_fn(state, MagicMock())
        ms_fn = multistep_aware_solver(fake_step_solver)  # type: ignore[arg-type]
        await ms_fn(state, MagicMock())

    assert len(step_calls) == 2
    assert mock_prov.call_count == 2
    # Step 0 got a.csv, step 1 got b.csv
    assert mock_prov.call_args_list[0][0][0][0].target_path == "/workspace/data/a.csv"
    assert mock_prov.call_args_list[1][0][0][0].target_path == "/workspace/data/b.csv"
    # Step 1 instruction was appended as a new user message
    assert any("Step 1 prompt" in str(m.content) for m in state.messages)
