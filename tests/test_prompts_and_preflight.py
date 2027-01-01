"""Tests for agent-matched submission prompts (Issue 6) and judge preflight checks (Issue 5)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput, ModelUsage, get_model
from inspect_ai.scorer import CORRECT, Score, Scorer, Target, scorer
from inspect_ai.solver import Generate, TaskState

from latchbiobench import (
    LatchBioAgent,
    gold_solver,
    latchbiobench,
    load_latchbiobench_dataset,
)
from latchbiobench.multistep import multistep_aware_solver
from latchbiobench.prompts import (
    MULTISTEP_STEP_INSTRUCTIONS,
    SUPPORTED_AGENTS,
    harbor_single_step_reminder,
    multistep_step_instructions,
    single_step_instructions,
    strip_upstream_eval_answer_tags,
)


def _offline_output(content: str) -> ModelOutput:
    out = ModelOutput.from_content("mockllm/model", content)
    out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    return out


def _assert_agent_completion_style(prompt: str, agent: LatchBioAgent | None) -> None:
    if agent == "react":
        assert "`submit()`" in prompt
        assert "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in prompt
    elif agent == "minisweagent":
        assert "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in prompt
        assert "submit()" not in prompt
    elif agent in ("claudecode", "openaicodex"):
        assert "final response" in prompt
        assert "submit()" not in prompt
        assert "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in prompt
    else:
        assert "submit()" not in prompt
        assert "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" not in prompt


@pytest.mark.parametrize("agent", [*SUPPORTED_AGENTS, None])
def test_single_step_instructions_tailored_to_each_agent(
    agent: LatchBioAgent | None,
) -> None:
    text = single_step_instructions("eval_answer.json", agent=agent)
    assert "eval_answer.json" in text
    assert "single valid JSON object" in text
    assert "raw JSON" in text
    assert "<EVAL_ANSWER>" in text
    assert "Do NOT wrap" in text
    assert "code fences" in text
    assert "try/except" in text
    _assert_agent_completion_style(text, agent)


@pytest.mark.parametrize("agent", [*SUPPORTED_AGENTS, None])
def test_harbor_single_step_reminder_tailored_to_each_agent(
    agent: LatchBioAgent | None,
) -> None:
    text = harbor_single_step_reminder("analysis_output.json", agent=agent)
    assert "analysis_output.json" in text
    assert "/workspace" in text
    assert "raw JSON" in text
    assert "<EVAL_ANSWER>" in text
    assert "code fences" in text
    _assert_agent_completion_style(text, agent)


@pytest.mark.parametrize("agent", [*SUPPORTED_AGENTS, None])
def test_multistep_step_instructions_tailored_to_each_agent(
    agent: LatchBioAgent | None,
) -> None:
    text = multistep_step_instructions(agent=agent)
    assert "/workspace/data" in text
    assert "`submit_answer`" in text
    assert "single `submit_answer` invocation" in text
    assert "--field <field1>" in text
    assert "--field <field2>" in text
    assert "--file evidence_report" in text
    assert "first non-empty `submit_answer` call immediately closes the step" in text
    assert 'Only AFTER `submit_answer` returns `"recorded": true`' in text
    _assert_agent_completion_style(text, agent)


def test_strip_upstream_eval_answer_tags_preserves_schema_and_removes_xml_tags() -> None:
    raw = 'Return EXACTLY:\n\n<EVAL_ANSWER>\n{"n_hvgs": <int>}\n</EVAL_ANSWER>\n\nNotes.'
    cleaned = strip_upstream_eval_answer_tags(raw)
    assert "<EVAL_ANSWER>" not in cleaned
    assert "</EVAL_ANSWER>" not in cleaned
    assert '{"n_hvgs": <int>}' in cleaned
    assert "Notes." in cleaned


def test_tier1_prompts_strip_upstream_eval_answer_wrapper_tags() -> None:
    ds = load_latchbiobench_dataset(tiers="tier1_json", shuffle=False)
    assert len(ds) == 38
    for sample in ds:
        assert isinstance(sample.input, str)
        body, _, critical = sample.input.partition("CRITICAL INSTRUCTIONS:")
        assert "<EVAL_ANSWER>" not in body, f"Unstripped <EVAL_ANSWER> in {sample.id}"
        assert "</EVAL_ANSWER>" not in body, f"Unstripped </EVAL_ANSWER> in {sample.id}"
        assert "Do NOT wrap the contents of `eval_answer.json` in `<EVAL_ANSWER>`" in critical


def test_default_multistep_constant_is_harness_neutral() -> None:
    assert "`submit_answer`" in MULTISTEP_STEP_INSTRUCTIONS
    assert "submit()" not in MULTISTEP_STEP_INSTRUCTIONS


def test_unknown_agent_rejected_by_prompt_helpers() -> None:
    with pytest.raises(ValueError, match="Unknown agent"):
        single_step_instructions("eval_answer.json", agent="unknown_cli")
    with pytest.raises(ValueError, match="Unknown agent"):
        harbor_single_step_reminder("eval_answer.json", agent="unknown_cli")
    with pytest.raises(ValueError, match="Unknown agent"):
        multistep_step_instructions(agent="unknown_cli")


@pytest.mark.parametrize("agent", SUPPORTED_AGENTS)
def test_task_factory_single_step_and_multistep_prompts_for_every_agent(
    agent: LatchBioAgent,
) -> None:
    # 1. Tier 1 single-step JSON task
    tier1_task = latchbiobench(
        agent=agent,
        benchmarks="spatialbench",
        shuffle=False,
    )
    tier1_sample = tier1_task.dataset[0]
    assert isinstance(tier1_sample.input, str)
    assert "eval_answer.json" in tier1_sample.input
    _assert_agent_completion_style(tier1_sample.input, agent)

    # 2. Harbor single-step task (whose prompt already names its answer_file)
    harbor_task = latchbiobench(
        agent=agent,
        benchmarks="oligodesignbench",
        shuffle=False,
    )
    harbor_sample = harbor_task.dataset[0]
    assert isinstance(harbor_sample.input, str)
    assert "eval_answer.json" in harbor_sample.input
    _assert_agent_completion_style(harbor_sample.input, agent)

    # 3. Multistep task (step 0 prompt)
    multistep_task = latchbiobench(
        agent=agent,
        benchmarks="cvdbench",
        rubric_model="mockllm/model",
        shuffle=False,
    )
    ms_sample = multistep_task.dataset[0]
    assert isinstance(ms_sample.input, str)
    assert "`submit_answer`" in ms_sample.input
    assert "/workspace/data" in ms_sample.input
    _assert_agent_completion_style(ms_sample.input, agent)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", SUPPORTED_AGENTS)
async def test_multistep_solver_subsequent_step_prompt_matches_agent(
    agent: LatchBioAgent,
) -> None:
    steps = [
        {
            "index": 0,
            "name": "step_0",
            "instruction": "Analyze step 0 data.",
            "data_files": [],
        },
        {
            "index": 1,
            "name": "step_1",
            "instruction": "Analyze step 1 data.",
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/step1.csv",
                    "target_path": "/workspace/data/step1.csv",
                }
            ],
        },
    ]

    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="cvdbench__prompt_test",
        epoch=1,
        input="Analyze step 0 data.",
        messages=[ChatMessageUser(content="Analyze step 0 data.")],
        metadata={
            "is_multistep": True,
            "multistep_config": {"answer_fields": ["report"], "steps": 2},
            "steps": steps,
        },
    )

    sandbox_answers: dict[str, dict[str, str]] = {}
    step_counter = {"n": 0}

    mock_sbx = MagicMock()
    mock_sbx.exec = AsyncMock(return_value=MagicMock(success=True, stderr=""))
    mock_sbx.write_file = AsyncMock()
    mock_sbx.read_file = AsyncMock(side_effect=lambda _p: json.dumps(sandbox_answers))

    async def fake_step_solver(s: TaskState, _gen: Generate) -> TaskState:
        idx = step_counter["n"]
        sandbox_answers[f"step_{idx}"] = {"report": f"step {idx} finding"}
        step_counter["n"] += 1
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=mock_sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock),
    ):
        ms_solver = multistep_aware_solver(fake_step_solver, agent=agent)  # type: ignore[arg-type]
        await ms_solver(state, MagicMock())

    step_1_messages = [
        str(m.content)
        for m in state.messages
        if isinstance(m, ChatMessageUser) and "Analyze step 1 data." in str(m.content)
    ]
    assert len(step_1_messages) == 1
    step_1_prompt = step_1_messages[0]
    assert "/workspace/data/step1.csv" in step_1_prompt
    assert "`submit_answer`" in step_1_prompt
    _assert_agent_completion_style(step_1_prompt, agent)


def test_default_agent_is_explicitly_react_without_silent_fallback() -> None:
    with patch(
        "latchbiobench.latchbiobench._load_inspect_swe",
        side_effect=AssertionError("_load_inspect_swe should not be called for default react"),
    ):
        task_obj = latchbiobench(
            benchmarks="spatialbench",
            shuffle=False,
        )
    sample = task_obj.dataset[0]
    assert isinstance(sample.input, str)
    _assert_agent_completion_style(sample.input, "react")

    # Requesting an inspect-swe CLI agent without inspect-swe installed fails explicitly
    with (
        patch(
            "latchbiobench.latchbiobench._load_inspect_swe",
            side_effect=ImportError("inspect-swe not installed"),
        ),
        pytest.raises(ImportError, match="inspect-swe"),
    ):
        latchbiobench(
            agent="minisweagent",
            benchmarks="spatialbench",
            shuffle=False,
        )


def test_custom_solver_uses_harness_neutral_prompts() -> None:
    task_obj = latchbiobench(
        benchmarks="spatialbench",
        solver=gold_solver(),
        shuffle=False,
    )
    sample = task_obj.dataset[0]
    assert isinstance(sample.input, str)
    assert "eval_answer.json" in sample.input
    _assert_agent_completion_style(sample.input, None)


def test_dataset_loader_accepts_agent_for_all_harnesses() -> None:
    for agent in SUPPORTED_AGENTS:
        ds = load_latchbiobench_dataset(
            benchmarks=["spatialbench", "cvdbench"],
            agent=agent,
            shuffle=False,
        )
        for sample in ds:
            assert isinstance(sample.input, str)
            _assert_agent_completion_style(sample.input, agent)


@pytest.mark.parametrize("agent", SUPPORTED_AGENTS)
def test_all_59_task_prompts_match_agent_without_contradictions(
    agent: LatchBioAgent,
) -> None:
    task_obj = latchbiobench(
        agent=agent,
        rubric_model="mockllm/model",
        shuffle=False,
    )
    assert len(task_obj.dataset) == 59
    for sample in task_obj.dataset:
        assert isinstance(sample.input, str)
        _assert_agent_completion_style(sample.input, agent)


# ---------------------------------------------------------------------------
# Issue 5: Judge configuration preflight checks
# ---------------------------------------------------------------------------


def test_preflight_fails_fast_when_rubric_tasks_included_without_judge() -> None:
    with pytest.raises(ValueError, match="include_rubric=false") as exc_info:
        latchbiobench(agent="react", shuffle=False)
    msg = str(exc_info.value)
    assert "--model-role grader=" in msg
    assert "rubric_model=" in msg


def test_preflight_fails_fast_for_single_rubric_benchmark_without_judge() -> None:
    with pytest.raises(ValueError, match="--model-role grader="):
        latchbiobench(agent="react", benchmarks="dietbench", shuffle=False)


def test_preflight_allows_deterministic_quick_start_without_judge() -> None:
    task_obj = latchbiobench(
        agent="react",
        include_rubric=False,
        shuffle=False,
    )
    assert len(task_obj.dataset) == 52


def test_preflight_allows_deterministic_benchmark_filter_without_judge() -> None:
    task_obj = latchbiobench(
        agent="react",
        benchmarks="spatialbench",
        shuffle=False,
    )
    assert len(task_obj.dataset) == 16


def test_preflight_accepts_explicit_rubric_model_string_or_model() -> None:
    task_from_str = latchbiobench(
        agent="react",
        benchmarks="dietbench",
        rubric_model="mockllm/model",
        shuffle=False,
    )
    assert len(task_from_str.dataset) == 1

    judge = get_model("mockllm/model")
    task_from_model = latchbiobench(
        agent="react",
        benchmarks="dietbench",
        rubric_model=judge,
        shuffle=False,
    )
    assert len(task_from_model.dataset) == 1


def test_preflight_rejects_blank_rubric_model_string() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        latchbiobench(
            agent="react",
            benchmarks="dietbench",
            rubric_model="   ",
            shuffle=False,
        )


def test_preflight_skipped_when_custom_scorer_supplied() -> None:
    @scorer(metrics=[])
    def dummy_scorer() -> Scorer:
        async def score(_state: TaskState, _target: Target) -> Score:
            return Score(value=CORRECT)

        return score  # type: ignore[return-value]

    task_obj = latchbiobench(
        agent="react",
        benchmarks="dietbench",
        scorer=dummy_scorer(),
        shuffle=False,
    )
    assert len(task_obj.dataset) == 1


def test_preflight_in_inspect_eval_fails_before_running_samples_without_grader_role(
    tmp_path: Path,
) -> None:
    mock_prov = AsyncMock()
    with (
        patch("latchbiobench.multistep.provision_data_assets", mock_prov),
        pytest.raises(ValueError, match="--model-role grader="),
    ):
        inspect_eval(
            tasks=latchbiobench,
            task_args={
                "benchmarks": "dietbench",
                "solver": gold_solver(),
                "sandbox": "local",
                "shuffle": False,
            },
            model="mockllm/model",
            limit=1,
            log_dir=str(tmp_path),
            display="none",
        )
    # Provisioning was never reached because preflight failed during task resolution
    mock_prov.assert_not_called()


def test_preflight_in_inspect_eval_succeeds_with_grader_role(tmp_path: Path) -> None:
    judge = get_model(
        "mockllm/model",
        custom_outputs=[_offline_output("Satisfied.\nVERDICT: YES") for _ in range(50)],
    )
    with patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock):
        [log] = inspect_eval(
            tasks=latchbiobench,
            task_args={
                "benchmarks": "dietbench",
                "solver": gold_solver(),
                "sandbox": "local",
                "shuffle": False,
            },
            model="mockllm/model",
            model_roles={"grader": judge},
            limit=1,
            log_dir=str(tmp_path),
            display="none",
        )
    assert log.status == "success"
