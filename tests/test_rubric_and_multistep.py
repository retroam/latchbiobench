"""Tests for Inspect model-graded rubric tasks and multistep orchestration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput, ModelUsage, get_model
from inspect_ai.solver import Generate, TaskState

from latchbiobench import build_gold_answer, load_latchbiobench_dataset
from latchbiobench.graders import evaluate_task_graders
from latchbiobench.graders.rubric import evaluate_rubric
from latchbiobench.multistep import (
    MULTISTEP_STATUS_STORE_KEY,
    MULTISTEP_SUBMISSIONS_STORE_KEY,
    multistep_aware_solver,
    setup_sample_data,
)


def _load_submit_answer_module() -> Any:
    script_path = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "latchbiobench"
        / "docker"
        / "harbor"
        / "submit_answer.py"
    )
    spec = importlib.util.spec_from_file_location("latchbiobench_submit_answer", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeFilesystemSandbox:
    """In-memory sandbox backed by ``tmp_path`` for realistic multistep/CLI tests."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.exec_calls: list[list[str]] = []

    def _resolve(self, path: str) -> Path:
        rel = path.lstrip("/")
        return self.root / rel

    async def write_file(self, path: str, contents: str | bytes) -> None:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(contents, bytes):
            target.write_bytes(contents)
        else:
            target.write_text(contents, encoding="utf-8")

    async def read_file(self, path: str, text: bool = True) -> str | bytes:
        target = self._resolve(path)
        if not target.exists():
            raise FileNotFoundError(path)
        return target.read_text(encoding="utf-8") if text else target.read_bytes()

    async def exec(self, cmd: list[str], **_kwargs: Any) -> MagicMock:
        self.exec_calls.append(cmd)
        if cmd[:2] == ["mkdir", "-p"]:
            for p in cmd[2:]:
                self._resolve(p).mkdir(parents=True, exist_ok=True)
        elif cmd[:2] == ["rm", "-f"]:
            for p in cmd[2:]:
                self._resolve(p).unlink(missing_ok=True)
        return MagicMock(success=True, stdout="", stderr="", returncode=0)


def _mock_output(content: str) -> ModelOutput:
    out = ModelOutput.from_content(model="mockllm/model", content=content)
    out.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    return out


def _mock_judge(verdict: str, count: int = 200):
    outputs = [
        _mock_output(f"Criterion checked carefully.\nVERDICT: {verdict}") for _ in range(count)
    ]
    return get_model("mockllm/model", custom_outputs=outputs)


def _make_multistep_state(
    steps: list[dict[str, Any]],
    *,
    answer_fields: list[str] | None = None,
) -> TaskState:
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id="cvdbench__test",
        epoch=1,
        input=str(steps[0]["instruction"]),
        messages=[ChatMessageUser(content=str(steps[0]["instruction"]))],
        metadata={
            "is_multistep": True,
            "answer_file": "/var/lib/multistep/eval_answer.json",
            "multistep_config": {
                "answer_fields": answer_fields or ["report"],
                "steps": len(steps),
            },
            "steps": steps,
        },
    )


def _two_step_spec() -> list[dict[str, Any]]:
    return [
        {
            "index": 0,
            "name": "step_0",
            "instruction": "Step 0 prompt",
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/a.csv",
                    "target_path": "/workspace/data/a.csv",
                }
            ],
        },
        {
            "index": 1,
            "name": "step_1",
            "instruction": "Step 1 prompt",
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/b.csv",
                    "target_path": "/workspace/data/b.csv",
                }
            ],
        },
    ]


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
    mixed_outputs = [
        _mock_output("Met.\nVERDICT: YES"),
        _mock_output("Met.\nVERDICT: YES"),
        _mock_output("Not triggered.\nVERDICT: NO"),
    ]
    model = get_model("mockllm/model", custom_outputs=mixed_outputs)
    res = await evaluate_rubric({"reason": "Detailed correct answer"}, config, judge_model=model)
    assert res.passed is True
    assert res.score == 1.0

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
            custom_outputs=[_mock_output(f"Checked.\nVERDICT: {v}") for v in verdicts],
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
async def test_multistep_solver_releases_data_per_step_and_records_store(
    tmp_path: Path,
) -> None:
    steps = _two_step_spec()
    state = _make_multistep_state(steps)
    sbx = _FakeFilesystemSandbox(tmp_path)
    submit_mod = _load_submit_answer_module()
    submit_mod.STATE_DIR = tmp_path / "var/lib/multistep"
    submit_mod.CONFIG_PATH = tmp_path / "etc/multistep/config.json"

    step_calls: list[int] = []

    async def fake_step_solver(s: TaskState, _gen: Generate) -> TaskState:
        idx = len(step_calls)
        step_calls.append(len(s.messages))
        res = submit_mod.record({"report": f"answer for step {idx}"})
        assert res["recorded"] is True
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock) as mock_prov,
    ):
        setup_fn = setup_sample_data()
        await setup_fn(state, MagicMock())
        ms_fn = multistep_aware_solver(fake_step_solver, agent="react")  # type: ignore[arg-type]
        await ms_fn(state, MagicMock())

    assert len(step_calls) == 2
    assert mock_prov.call_count == 2
    assert mock_prov.call_args_list[0][0][0][0].target_path == "/workspace/data/a.csv"
    assert mock_prov.call_args_list[1][0][0][0].target_path == "/workspace/data/b.csv"
    assert any("Step 1 prompt" in str(m.content) for m in state.messages)
    assert any("submit()" in str(m.content) for m in state.messages)

    submissions = state.store.get(MULTISTEP_SUBMISSIONS_STORE_KEY)
    assert submissions == {
        "step_0": {"report": "answer for step 0"},
        "step_1": {"report": "answer for step 1"},
    }
    status = state.store.get(MULTISTEP_STATUS_STORE_KEY)
    assert status == {
        "expected_steps": 2,
        "completed_steps": [0, 1],
        "terminated_early": False,
        "missing_step": None,
        "termination_reason": None,
    }
    assert not (tmp_path / "var/lib/multistep/current_step").exists()


@pytest.mark.asyncio
async def test_multistep_missing_submission_blocks_next_step_and_terminates(
    tmp_path: Path,
) -> None:
    steps = _two_step_spec()
    state = _make_multistep_state(steps)
    sbx = _FakeFilesystemSandbox(tmp_path)
    step_calls = 0

    async def no_submit_solver(s: TaskState, _gen: Generate) -> TaskState:
        nonlocal step_calls
        step_calls += 1
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock) as mock_prov,
    ):
        await setup_sample_data()(state, MagicMock())
        await multistep_aware_solver(no_submit_solver)(state, MagicMock())  # type: ignore[arg-type]

    # Step 1 must never execute and its data must never be released.
    assert step_calls == 1
    assert mock_prov.call_count == 1
    assert mock_prov.call_args_list[0][0][0][0].target_path == "/workspace/data/a.csv"
    assert not any("Step 1 prompt" in str(m.content) for m in state.messages)
    assert state.completed is True
    assert not (tmp_path / "var/lib/multistep/current_step").exists()

    assert state.store.get(MULTISTEP_SUBMISSIONS_STORE_KEY) == {}
    status = state.store.get(MULTISTEP_STATUS_STORE_KEY)
    assert status["terminated_early"] is True
    assert status["missing_step"] == 0
    assert status["completed_steps"] == []
    assert status["expected_steps"] == 2
    assert "Step 0" in status["termination_reason"]


@pytest.mark.asyncio
async def test_multistep_missing_submission_on_later_step_preserves_prior_and_stops(
    tmp_path: Path,
) -> None:
    steps = [
        *_two_step_spec(),
        {
            "index": 2,
            "name": "step_2",
            "instruction": "Step 2 prompt",
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/c.csv",
                    "target_path": "/workspace/data/c.csv",
                }
            ],
        },
    ]
    state = _make_multistep_state(steps)
    sbx = _FakeFilesystemSandbox(tmp_path)
    submit_mod = _load_submit_answer_module()
    submit_mod.STATE_DIR = tmp_path / "var/lib/multistep"
    submit_mod.CONFIG_PATH = tmp_path / "etc/multistep/config.json"

    calls = 0

    async def partial_solver(s: TaskState, _gen: Generate) -> TaskState:
        nonlocal calls
        if calls == 0:
            assert submit_mod.record({"report": "valid step 0"})["recorded"] is True
        elif calls == 1:
            # Write only whitespace/empty value directly to simulate invalid submission
            ans_path = tmp_path / "var/lib/multistep/eval_answer.json"
            cur = json.loads(ans_path.read_text(encoding="utf-8"))
            cur["step_1"] = {"report": "   "}
            ans_path.write_text(json.dumps(cur), encoding="utf-8")
        calls += 1
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock) as mock_prov,
    ):
        await setup_sample_data()(state, MagicMock())
        await multistep_aware_solver(partial_solver)(state, MagicMock())  # type: ignore[arg-type]

    assert calls == 2
    # Step 2 data (c.csv) must NOT be provisioned.
    assert mock_prov.call_count == 2
    provisioned_targets = [c[0][0][0].target_path for c in mock_prov.call_args_list]
    assert provisioned_targets == ["/workspace/data/a.csv", "/workspace/data/b.csv"]
    assert not any("Step 2 prompt" in str(m.content) for m in state.messages)

    assert state.store.get(MULTISTEP_SUBMISSIONS_STORE_KEY) == {
        "step_0": {"report": "valid step 0"},
    }
    status = state.store.get(MULTISTEP_STATUS_STORE_KEY)
    assert status["terminated_early"] is True
    assert status["missing_step"] == 1
    assert status["completed_steps"] == [0]
    assert status["expected_steps"] == 3


@pytest.mark.asyncio
async def test_multistep_duplicate_submission_keeps_first_submission(
    tmp_path: Path,
) -> None:
    steps = _two_step_spec()
    state = _make_multistep_state(steps)
    sbx = _FakeFilesystemSandbox(tmp_path)
    submit_mod = _load_submit_answer_module()
    submit_mod.STATE_DIR = tmp_path / "var/lib/multistep"
    submit_mod.CONFIG_PATH = tmp_path / "etc/multistep/config.json"

    step_idx = 0

    async def dup_submitting_solver(s: TaskState, _gen: Generate) -> TaskState:
        nonlocal step_idx
        first = submit_mod.record({"report": f"first submission step {step_idx}"})
        second = submit_mod.record({"report": f"second submission step {step_idx}"})
        assert first["recorded"] is True
        assert second["recorded"] is False
        assert "Already recorded" in second["message"]
        step_idx += 1
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock),
    ):
        await setup_sample_data()(state, MagicMock())
        await multistep_aware_solver(dup_submitting_solver)(state, MagicMock())  # type: ignore[arg-type]

    submissions = state.store.get(MULTISTEP_SUBMISSIONS_STORE_KEY)
    assert submissions == {
        "step_0": {"report": "first submission step 0"},
        "step_1": {"report": "first submission step 1"},
    }


@pytest.mark.asyncio
async def test_multistep_post_submission_edit_to_earlier_answer_is_ignored(
    tmp_path: Path,
) -> None:
    steps = _two_step_spec()
    state = _make_multistep_state(steps)
    sbx = _FakeFilesystemSandbox(tmp_path)
    submit_mod = _load_submit_answer_module()
    submit_mod.STATE_DIR = tmp_path / "var/lib/multistep"
    submit_mod.CONFIG_PATH = tmp_path / "etc/multistep/config.json"

    step_idx = 0

    async def tampering_solver(s: TaskState, _gen: Generate) -> TaskState:
        nonlocal step_idx
        if step_idx == 0:
            res = submit_mod.record({"report": "original step 0 answer"})
            assert res["recorded"] is True
        else:
            # After step 1 data is released, agent tampers with step_0 in the writable sandbox file.
            res = submit_mod.record({"report": "legitimate step 1 answer"})
            assert res["recorded"] is True
            ans_path = tmp_path / "var/lib/multistep/eval_answer.json"
            tampered = json.loads(ans_path.read_text(encoding="utf-8"))
            tampered["step_0"] = {"report": "TAMPERED using step 1 data!"}
            ans_path.write_text(json.dumps(tampered), encoding="utf-8")
        step_idx += 1
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock),
    ):
        await setup_sample_data()(state, MagicMock())
        await multistep_aware_solver(tampering_solver)(state, MagicMock())  # type: ignore[arg-type]

    # Sandbox file was mutated by the agent...
    sandbox_payload = json.loads(
        (tmp_path / "var/lib/multistep/eval_answer.json").read_text(encoding="utf-8")
    )
    assert sandbox_payload["step_0"]["report"] == "TAMPERED using step 1 data!"

    # ...but evaluator-controlled state preserved the original step_0 submission!
    submissions = state.store.get(MULTISTEP_SUBMISSIONS_STORE_KEY)
    assert submissions == {
        "step_0": {"report": "original step 0 answer"},
        "step_1": {"report": "legitimate step 1 answer"},
    }
    status = state.store.get(MULTISTEP_STATUS_STORE_KEY)
    assert status["terminated_early"] is False
    assert status["completed_steps"] == [0, 1]


@pytest.mark.asyncio
async def test_multistep_rejects_unknown_fields_and_corrupted_json(
    tmp_path: Path,
) -> None:
    steps = _two_step_spec()
    state = _make_multistep_state(steps, answer_fields=["report"])
    sbx = _FakeFilesystemSandbox(tmp_path)

    async def bad_field_solver(s: TaskState, _gen: Generate) -> TaskState:
        ans_path = tmp_path / "var/lib/multistep/eval_answer.json"
        ans_path.write_text(
            json.dumps({"step_0": {"not_a_real_field": "oops"}}),
            encoding="utf-8",
        )
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock) as mock_prov,
    ):
        await setup_sample_data()(state, MagicMock())
        await multistep_aware_solver(bad_field_solver)(state, MagicMock())  # type: ignore[arg-type]

    assert mock_prov.call_count == 1
    status = state.store.get(MULTISTEP_STATUS_STORE_KEY)
    assert status["terminated_early"] is True
    assert status["missing_step"] == 0
    assert "unknown field" in status["termination_reason"]


def test_submit_answer_cli_edge_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    submit_mod = _load_submit_answer_module()
    state_dir = tmp_path / "state"
    cfg_path = tmp_path / "config.json"
    state_dir.mkdir(parents=True)
    cfg_path.write_text(json.dumps({"answer_fields": ["report", "score"]}), encoding="utf-8")

    submit_mod.STATE_DIR = state_dir
    submit_mod.CONFIG_PATH = cfg_path

    # No open step
    no_step = submit_mod.record({"report": "hello"})
    assert no_step["recorded"] is False
    assert "No step is open" in no_step["message"]

    # Open step 0 -> unknown field rejected
    (state_dir / "current_step").write_text("0\n", encoding="utf-8")
    unknown = submit_mod.record({"bogus": "val"})
    assert unknown["recorded"] is False
    assert "Unknown answer field" in unknown["message"]

    # Empty fields rejected
    empty = submit_mod.record({"report": "   "})
    assert empty["recorded"] is False
    assert "Nothing to record" in empty["message"]

    # Valid CLI submission + duplicate rejection
    assert submit_mod.main(["--field", "report", "first answer"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["recorded"] is True

    assert submit_mod.main(["--field", "report", "second answer"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["recorded"] is False
    assert "Already recorded" in out2["message"]

    saved = json.loads((state_dir / "eval_answer.json").read_text(encoding="utf-8"))
    assert saved["step_0"]["report"] == "first answer"

    # Corrupted eval_answer.json handled cleanly without traceback
    (state_dir / "current_step").write_text("1\n", encoding="utf-8")
    (state_dir / "eval_answer.json").write_text("{corrupt", encoding="utf-8")
    corrupt = submit_mod.record({"report": "step 1"})
    assert corrupt["recorded"] is False
    assert "corrupted" in corrupt["message"]


@pytest.mark.asyncio
async def test_multistep_step_prompt_matches_non_react_agent(tmp_path: Path) -> None:
    steps = _two_step_spec()
    state = _make_multistep_state(steps)
    sbx = _FakeFilesystemSandbox(tmp_path)
    submit_mod = _load_submit_answer_module()
    submit_mod.STATE_DIR = tmp_path / "var/lib/multistep"
    submit_mod.CONFIG_PATH = tmp_path / "etc/multistep/config.json"

    step_idx = 0

    async def ok_solver(s: TaskState, _gen: Generate) -> TaskState:
        nonlocal step_idx
        assert submit_mod.record({"report": f"step {step_idx}"})["recorded"] is True
        step_idx += 1
        s.completed = True
        return s

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", new_callable=AsyncMock),
    ):
        await setup_sample_data()(state, MagicMock())
        await multistep_aware_solver(ok_solver, agent="claudecode")(state, MagicMock())  # type: ignore[arg-type]

    step1_messages = [str(m.content) for m in state.messages if "Step 1 prompt" in str(m.content)]
    assert len(step1_messages) == 1
    assert "submit_answer" in step1_messages[0]
    assert "submit()" not in step1_messages[0]
