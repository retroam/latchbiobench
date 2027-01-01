"""Tests for trusted host-side data provisioning, time budgeting, and size filtering."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, ModelName
from inspect_ai.scorer import CORRECT, Score, Target, scorer
from inspect_ai.solver import Generate, TaskState, solver

from latchbiobench.data_manifest import DataAsset, SplitPartAsset
from latchbiobench.dataset import (
    ESTIMATED_SPLIT_TASK_BYTES,
    estimate_task_data_bytes,
    load_latchbiobench_dataset,
)
from latchbiobench.multistep import (
    MULTISTEP_SUBMISSIONS_STORE_KEY,
    PROVISIONING_ELAPSED_STORE_KEY,
    multistep_aware_solver,
    provision_data_assets,
    provision_split_parts,
    setup_sample_data,
)


class _InMemorySandbox:
    """Minimal sandbox stub backed by an in-memory file map."""

    def __init__(self) -> None:
        self.files: dict[str, bytes | str] = {}
        self.exec_calls: list[list[str]] = []

    async def write_file(self, path: str, contents: str | bytes) -> None:
        self.files[path] = contents

    async def read_file(self, path: str, text: bool = True) -> str | bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        data = self.files[path]
        if text and isinstance(data, bytes):
            return data.decode("utf-8")
        if not text and isinstance(data, str):
            return data.encode("utf-8")
        return data

    async def exec(self, cmd: list[str], **_kwargs: Any) -> MagicMock:
        self.exec_calls.append(cmd)
        if cmd[:2] == ["rm", "-f"]:
            for p in cmd[2:]:
                self.files.pop(p, None)
        return MagicMock(success=True, stdout="", stderr="", returncode=0)


@scorer(metrics=[])
def _always_correct_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        del state, target
        return Score(value=CORRECT)

    return score


def test_slow_setup_download_does_not_exhaust_agent_working_limit(tmp_path: Path) -> None:
    """A simulated slow setup download (> working_limit) must not consume agent budget."""
    sbx = _InMemorySandbox()

    async def slow_provision(assets: list[DataAsset], *, download_timeout: float = 6000) -> None:
        await asyncio.sleep(1.5)
        for asset in assets:
            await sbx.write_file(asset.target_path, b"downloaded")

    @solver
    def fast_agent():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            del generate
            await asyncio.sleep(0.1)
            state.completed = True
            return state

        return solve

    sample = Sample(
        id="slow_setup_sample",
        input="Solve quickly after slow download",
        target="ok",
        metadata={
            "is_multistep": False,
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/big.h5ad",
                    "target_path": "big.h5ad",
                }
            ],
        },
    )

    task_obj = Task(
        dataset=[sample],
        setup=setup_sample_data(download_timeout=10),
        solver=multistep_aware_solver(fast_agent(), download_timeout=10),
        scorer=_always_correct_scorer(),
        working_limit=1,
        time_limit=11,
    )

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", side_effect=slow_provision),
    ):
        [log] = inspect_eval(
            tasks=task_obj,
            model="mockllm/model",
            log_dir=str(tmp_path),
            display="none",
        )

    assert log.status == "success"
    assert log.samples is not None
    assert len(log.samples) == 1
    logged = log.samples[0]
    assert logged.limit is None
    assert logged.total_time is not None
    assert logged.total_time >= 1.5
    assert logged.working_time is not None
    assert logged.working_time < 1.0
    assert logged.store[PROVISIONING_ELAPSED_STORE_KEY] >= 1.4
    assert sbx.files["big.h5ad"] == b"downloaded"


def test_slow_between_step_downloads_do_not_exhaust_agent_working_limit(
    tmp_path: Path,
) -> None:
    """Simulated slow downloads between multistep steps must not consume working_limit."""
    sbx = _InMemorySandbox()

    async def slow_step_provision(
        assets: list[DataAsset], *, download_timeout: float = 6000
    ) -> None:
        await asyncio.sleep(0.8)
        for asset in assets:
            await sbx.write_file(asset.target_path, b"step-data")

    step_counter = 0

    @solver
    def fast_multistep_agent():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            nonlocal step_counter
            del generate
            await asyncio.sleep(0.05)
            existing = json.loads(str(await sbx.read_file("/var/lib/multistep/eval_answer.json")))
            existing[f"step_{step_counter}"] = {"report": f"step {step_counter} ok"}
            await sbx.write_file("/var/lib/multistep/eval_answer.json", json.dumps(existing))
            step_counter += 1
            state.completed = True
            return state

        return solve

    steps = [
        {
            "index": 0,
            "name": "step_0",
            "instruction": "Step 0",
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/s0.csv",
                    "target_path": "/workspace/data/s0.csv",
                }
            ],
        },
        {
            "index": 1,
            "name": "step_1",
            "instruction": "Step 1",
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/s1.csv",
                    "target_path": "/workspace/data/s1.csv",
                }
            ],
        },
    ]

    sample = Sample(
        id="slow_multistep_sample",
        input="Step 0",
        target="ok",
        metadata={
            "is_multistep": True,
            "multistep_config": {"answer_fields": ["report"], "steps": 2},
            "steps": steps,
        },
    )

    task_obj = Task(
        dataset=[sample],
        setup=setup_sample_data(download_timeout=10),
        solver=multistep_aware_solver(fast_multistep_agent(), download_timeout=10),
        scorer=_always_correct_scorer(),
        working_limit=1,
        time_limit=11,
    )

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", side_effect=slow_step_provision),
    ):
        [log] = inspect_eval(
            tasks=task_obj,
            model="mockllm/model",
            log_dir=str(tmp_path),
            display="none",
        )

    assert log.status == "success"
    assert log.samples is not None
    assert len(log.samples) == 1
    logged = log.samples[0]
    assert logged.limit is None
    # Two 0.8s downloads = 1.6s total (> working_limit=1s), yet working_time stays < 1s.
    assert logged.total_time is not None
    assert logged.total_time >= 1.6
    assert logged.working_time is not None
    assert logged.working_time < 1.0
    assert logged.store[MULTISTEP_SUBMISSIONS_STORE_KEY] == {
        "step_0": {"report": "step 0 ok"},
        "step_1": {"report": "step 1 ok"},
    }


def test_working_limit_still_enforced_on_slow_agent(tmp_path: Path) -> None:
    """Ensure working_limit still stops a slow agent even when downloads are excluded."""
    sbx = _InMemorySandbox()

    @solver
    def slow_agent():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            del generate
            await asyncio.sleep(2.5)
            state.completed = True
            return state

        return solve

    sample = Sample(
        id="slow_agent_sample",
        input="Take too long",
        target="ok",
        metadata={"is_multistep": False, "data_files": []},
    )
    task_obj = Task(
        dataset=[sample],
        setup=setup_sample_data(download_timeout=10),
        solver=multistep_aware_solver(slow_agent(), download_timeout=10),
        scorer=_always_correct_scorer(),
        working_limit=1,
        time_limit=11,
    )

    with patch("latchbiobench.multistep.get_sandbox", return_value=sbx):
        [log] = inspect_eval(
            tasks=task_obj,
            model="mockllm/model",
            log_dir=str(tmp_path),
            display="none",
        )

    assert log.samples is not None
    assert len(log.samples) == 1
    logged = log.samples[0]
    assert logged.limit is not None
    assert logged.limit.type == "working"


@pytest.mark.asyncio
async def test_download_timeout_enforced_separately() -> None:
    sbx = _InMemorySandbox()

    async def hanging_provision(
        _assets: list[DataAsset], *, download_timeout: float = 6000
    ) -> None:
        await asyncio.sleep(2.0)

    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="timeout_sample",
        epoch=1,
        input="hi",
        messages=[ChatMessageUser(content="hi")],
        metadata={
            "is_multistep": False,
            "data_files": [
                {
                    "source": "github_raw",
                    "url": "https://example.com/file.csv",
                    "target_path": "file.csv",
                }
            ],
        },
    )

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", side_effect=hanging_provision),
        pytest.raises(TimeoutError),
    ):
        await setup_sample_data(download_timeout=0.15)(state, MagicMock())


@pytest.mark.asyncio
async def test_cumulative_download_timeout_enforced_across_multistep_steps() -> None:
    sbx = _InMemorySandbox()

    async def slow_step_provision(
        _assets: list[DataAsset], *, download_timeout: float = 6000
    ) -> None:
        await asyncio.sleep(0.25)

    step_idx = 0

    async def quick_submit(state: TaskState, _generate: Generate) -> TaskState:
        nonlocal step_idx
        existing = json.loads(str(await sbx.read_file("/var/lib/multistep/eval_answer.json")))
        existing[f"step_{step_idx}"] = {"report": f"ok {step_idx}"}
        await sbx.write_file("/var/lib/multistep/eval_answer.json", json.dumps(existing))
        step_idx += 1
        state.completed = True
        return state

    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="multistep_timeout_sample",
        epoch=1,
        input="Step 0",
        messages=[ChatMessageUser(content="Step 0")],
        metadata={
            "is_multistep": True,
            "multistep_config": {"answer_fields": ["report"], "steps": 2},
            "steps": [
                {
                    "index": 0,
                    "name": "step_0",
                    "instruction": "Step 0",
                    "data_files": [
                        {
                            "source": "github_raw",
                            "url": "https://example.com/s0.csv",
                            "target_path": "/workspace/data/s0.csv",
                        }
                    ],
                },
                {
                    "index": 1,
                    "name": "step_1",
                    "instruction": "Step 1",
                    "data_files": [
                        {
                            "source": "github_raw",
                            "url": "https://example.com/s1.csv",
                            "target_path": "/workspace/data/s1.csv",
                        }
                    ],
                },
            ],
        },
    )

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("latchbiobench.multistep.provision_data_assets", side_effect=slow_step_provision),
    ):
        await setup_sample_data(download_timeout=0.35)(state, MagicMock())
        ms_solver = multistep_aware_solver(quick_submit, download_timeout=0.35)  # type: ignore[arg-type]
        with pytest.raises(TimeoutError):
            await ms_solver(state, MagicMock())


@pytest.mark.asyncio
async def test_host_side_http_and_hf_provisioning_and_sha_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LATCHBIOBENCH_CACHE_DIR", str(tmp_path / "cache"))
    sbx = _InMemorySandbox()

    payload = b"col1,col2\n1,2\n"
    expected_sha = hashlib.sha256(payload).hexdigest()

    hf_file = tmp_path / "hf_cached.h5ad"
    hf_file.write_bytes(b"H5AD_BINARY_DATA")

    def fake_urlopen(req: Any, timeout: float | None = None) -> io.BytesIO:
        return io.BytesIO(payload)

    assets = [
        DataAsset(
            source="github_raw",
            url="https://example.com/data.csv",
            target_path="/workspace/data/data.csv",
            sha256=expected_sha,
        ),
        DataAsset(
            source="huggingface",
            repo_id="org/repo",
            revision="abc123",
            rfilename="file.h5ad",
            target_path="file.h5ad",
        ),
    ]

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("urllib.request.urlopen", side_effect=fake_urlopen),
        patch("latchbiobench.multistep.hf_hub_download", return_value=str(hf_file)),
    ):
        await provision_data_assets(assets, download_timeout=30)

    # Only parent directory creation ran in-container (via absolute /bin/mkdir); no download commands ran.
    assert sbx.exec_calls == [["/bin/mkdir", "-p", "/workspace/data"]]
    assert sbx.files["/workspace/data/data.csv"] == payload
    assert sbx.files["file.h5ad"] == b"H5AD_BINARY_DATA"

    # SHA-256 mismatch must fail on the host before touching the sandbox
    bad_asset = [
        DataAsset(
            source="github_release",
            url="https://example.com/corrupt.bin",
            target_path="/workspace/data/corrupt.bin",
            sha256="0" * 64,
        )
    ]
    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("urllib.request.urlopen", side_effect=fake_urlopen),
        pytest.raises(RuntimeError, match="SHA-256 mismatch"),
    ):
        await provision_data_assets(bad_asset, download_timeout=30)
    assert "/workspace/data/corrupt.bin" not in sbx.files
    assert sbx.exec_calls == [["/bin/mkdir", "-p", "/workspace/data"]]


@pytest.mark.asyncio
async def test_host_side_split_part_reassembly_and_docker_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LATCHBIOBENCH_CACHE_DIR", str(tmp_path / "cache"))
    chunks = {
        "https://example.com/f.part-00": b"part0-",
        "https://example.com/f.part-01": b"part1",
    }
    full = b"part0-part1"
    expected_sha = hashlib.sha256(full).hexdigest()

    def fake_urlopen(req: Any, timeout: float | None = None) -> io.BytesIO:
        return io.BytesIO(chunks[req.full_url])

    # Mock a Docker sandbox connection to verify O(1)-memory `docker exec -i` streaming path.
    docker_sbx = MagicMock()
    docker_sbx.connection = AsyncMock(
        return_value=MagicMock(type="docker", container="latch-test-ctr")
    )
    docker_sbx.exec = AsyncMock(return_value=MagicMock(success=True, stderr=""))

    captured_stdin: list[bytes] = []
    captured_cmd: list[tuple[Any, ...]] = []

    async def fake_create_subprocess_exec(*cmd: Any, **kwargs: Any) -> MagicMock:
        captured_cmd.append(cmd)
        stdin_f = kwargs["stdin"]
        captured_stdin.append(stdin_f.read())
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(b"", b""))
        return proc

    parts = [
        SplitPartAsset(
            filename="f.fastq.gz",
            target_path="/workspace/data/f.fastq.gz",
            part_urls=tuple(chunks.keys()),
            sha256=expected_sha,
        )
    ]

    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=docker_sbx),
        patch("urllib.request.urlopen", side_effect=fake_urlopen),
        patch("asyncio.create_subprocess_exec", side_effect=fake_create_subprocess_exec),
    ):
        await provision_split_parts(parts, download_timeout=30)

    docker_sbx.exec.assert_awaited_once()
    exec_args, exec_kwargs = docker_sbx.exec.await_args
    assert exec_args == (["/bin/mkdir", "-p", "/workspace/data"],)
    assert 1 <= exec_kwargs["timeout"] <= 30
    assert len(captured_cmd) == 1
    assert captured_cmd[0][:5] == ("docker", "exec", "-i", "latch-test-ctr", "/bin/sh")
    assert "PATH=/usr/sbin:/usr/bin:/sbin:/bin" in captured_cmd[0][6]
    assert captured_cmd[0][-1] == "/workspace/data/f.fastq.gz"
    assert captured_stdin == [full]


@pytest.mark.asyncio
async def test_modal_provisioning_uses_isolated_python_and_falls_back_when_network_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LATCHBIOBENCH_CACHE_DIR", str(tmp_path / "cache"))
    payload = b"modal-fallback-data"
    expected_sha = hashlib.sha256(payload).hexdigest()

    class ModalSandboxEnvironment(_InMemorySandbox):
        async def exec(self, cmd: list[str], **kwargs: Any) -> MagicMock:
            self.exec_calls.append(cmd)
            if cmd[:2] == ["python3", "-I"]:
                return MagicMock(
                    success=False, stdout="", stderr="URLError: network blocked", returncode=1
                )
            return MagicMock(success=True, stdout="", stderr="", returncode=0)

    sbx = ModalSandboxEnvironment()
    assets = [
        DataAsset(
            source="github_raw",
            url="https://example.com/modal.csv",
            target_path="/workspace/data/modal.csv",
            sha256=expected_sha,
        )
    ]
    with (
        patch("latchbiobench.multistep.get_sandbox", return_value=sbx),
        patch("urllib.request.urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(payload)),
    ):
        await provision_data_assets(assets, download_timeout=30)

    # First tried isolated python3 -I inside Modal, then fell back cleanly to host download + write_file
    assert sbx.exec_calls[0][:3] == ["python3", "-I", "-c"]
    assert sbx.files["/workspace/data/modal.csv"] == payload


@pytest.mark.asyncio
async def test_multistep_config_hides_future_step_answer_fields_until_unlocked() -> None:
    sbx = _InMemorySandbox()
    steps = [
        {
            "index": 0,
            "name": "step_0",
            "instruction": "Report `evidence_report` and `step0_metric` now.",
            "data_files": [],
        },
        {
            "index": 1,
            "name": "step_1",
            "instruction": "Now report `evidence_report` and `step1_secret_field`.",
            "data_files": [],
        },
    ]
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id="cvdbench__schema_isolation_test",
        epoch=1,
        input=steps[0]["instruction"],
        messages=[ChatMessageUser(content=steps[0]["instruction"])],
        metadata={
            "is_multistep": True,
            "multistep_config": {
                "answer_fields": ["evidence_report", "step0_metric", "step1_secret_field"],
                "steps": 2,
            },
            "steps": steps,
        },
    )

    seen_configs: list[list[str]] = []

    async def inspecting_step_solver(s: TaskState, _gen: Generate) -> TaskState:
        cfg = json.loads(str(await sbx.read_file("/etc/multistep/config.json")))
        idx = int(str(await sbx.read_file("/var/lib/multistep/current_step")).strip())
        seen_configs.append(list(cfg["answer_fields"]))
        existing = json.loads(str(await sbx.read_file("/var/lib/multistep/eval_answer.json")))
        if idx == 0:
            existing["step_0"] = {"evidence_report": "ok0", "step0_metric": "10"}
        else:
            existing["step_1"] = {"evidence_report": "ok1", "step1_secret_field": "20"}
        await sbx.write_file("/var/lib/multistep/eval_answer.json", json.dumps(existing))
        s.completed = True
        return s

    with patch("latchbiobench.multistep.get_sandbox", return_value=sbx):
        await setup_sample_data()(state, MagicMock())
        # Immediately after setup (before step 0 starts), step1_secret_field is NOT leaked.
        setup_cfg = json.loads(str(await sbx.read_file("/etc/multistep/config.json")))
        assert setup_cfg["answer_fields"] == ["evidence_report", "step0_metric"]

        ms_solver = multistep_aware_solver(inspecting_step_solver)  # type: ignore[arg-type]
        await ms_solver(state, MagicMock())

    assert seen_configs == [
        ["evidence_report", "step0_metric"],
        ["evidence_report", "step0_metric", "step1_secret_field"],
    ]

    # Verify against all real cvdbench multistep tasks: Step 0 never leaks future fields
    ds = load_latchbiobench_dataset(benchmarks="cvdbench", shuffle=False)
    for sample in ds:
        assert sample.metadata is not None
        sample_sbx = _InMemorySandbox()
        s_state = TaskState(
            model=ModelName("mockllm/model"),
            sample_id=str(sample.id),
            epoch=1,
            input=str(sample.input),
            messages=[ChatMessageUser(content=str(sample.input))],
            metadata=dict(sample.metadata),
        )
        with patch("latchbiobench.multistep.get_sandbox", return_value=sample_sbx):
            await setup_sample_data()(s_state, MagicMock())
        step0_cfg = json.loads(str(await sample_sbx.read_file("/etc/multistep/config.json")))
        all_fields = sample.metadata["multistep_config"]["answer_fields"]
        assert len(step0_cfg["answer_fields"]) < len(all_fields), (
            f"Expected Step 0 config for {sample.id} to hide future step fields"
        )


def test_size_based_dataset_filter_and_include_large_files() -> None:
    full = load_latchbiobench_dataset(shuffle=False)
    assert len(full) == 59

    # include_large_files=False excludes only the split-file task (backward-compatible scope).
    no_split = load_latchbiobench_dataset(include_large_files=False, shuffle=False)
    assert len(no_split) == 58
    assert all(s.id != "stibacterialbench__eval-240730" for s in no_split)
    # Multi-GB Tier 1 tasks are still present unless max_data_size_mb is set.
    assert any(s.id == "spatialbench__SPATIAL10_genome_wide_de_pct" for s in no_split)

    # max_data_size_mb=1000 excludes all >1 GB Tier 1 tasks AND the ~4.9 GB split-file task.
    under_1gb = load_latchbiobench_dataset(max_data_size_mb=1000, shuffle=False)
    under_1gb_ids = {s.id for s in under_1gb}
    assert "stibacterialbench__eval-240730" not in under_1gb_ids
    assert "spatialbench__SPATIAL10_genome_wide_de_pct" not in under_1gb_ids
    assert "spatialbench__SPATIAL07_sex_housekeeping_de" not in under_1gb_ids
    assert "variantbench__cis_mr_bcaa" not in under_1gb_ids
    assert "spatialbench__NORM01_batch_correction" not in under_1gb_ids
    assert len(under_1gb) == 49
    for sample in under_1gb:
        assert sample.metadata is not None
        assert sample.metadata["estimated_data_size_bytes"] <= 1_000_000_000

    # Stricter smoke filter (500 MB) drops additional ~640-704 MB tasks too.
    under_500mb = load_latchbiobench_dataset(max_data_size_mb=500, shuffle=False)
    assert len(under_500mb) < len(under_1gb)
    assert all(
        s.metadata["estimated_data_size_bytes"] <= 500_000_000 for s in under_500mb if s.metadata
    )

    # Known estimate helper check
    assert (
        estimate_task_data_bytes(
            {"id": "stibacterialbench__eval-240730", "split_parts": [{"filename": "a"}]}
        )
        == ESTIMATED_SPLIT_TASK_BYTES["stibacterialbench__eval-240730"]
    )

    with pytest.raises(ValueError, match="non-negative"):
        load_latchbiobench_dataset(max_data_size_mb=-1, shuffle=False)
