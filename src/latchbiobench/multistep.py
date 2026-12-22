"""Data provisioning and multistep orchestration for LatchBioBench sandboxes."""

from __future__ import annotations

import inspect
import json
import logging
from typing import Any

from inspect_ai.agent import Agent, as_solver
from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox as get_sandbox

from latchbiobench.data_manifest import (
    DataAsset,
    SplitPartAsset,
    parse_data_assets,
    parse_split_parts,
)
from latchbiobench.prompts import MULTISTEP_STEP_INSTRUCTIONS

logger = logging.getLogger(__name__)

DEFAULT_DOWNLOAD_TIMEOUT = 6000
_GB_BYTES = 1024**3

_HF_DOWNLOAD_SCRIPT = """
import os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, revision, rfilename, target_path = sys.argv[1:5]
cached = hf_hub_download(
    repo_id=repo_id,
    repo_type="dataset",
    filename=rfilename,
    revision=revision,
)
dst = Path(target_path)
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(cached, dst)
"""

_HTTP_DOWNLOAD_SCRIPT = """
import hashlib, sys, urllib.request
from pathlib import Path

url, target_path, expected_sha = sys.argv[1:4]
dst = Path(target_path)
dst.parent.mkdir(parents=True, exist_ok=True)
tmp = dst.with_suffix(dst.suffix + ".part")
req = urllib.request.Request(url, headers={"User-Agent": "latchbiobench"})
h = hashlib.sha256()
with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
    while True:
        chunk = resp.read(1024 * 1024)
        if not chunk:
            break
        out.write(chunk)
        h.update(chunk)
if expected_sha and h.hexdigest() != expected_sha:
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"SHA-256 mismatch for {dst}: expected {expected_sha}, got {h.hexdigest()}")
tmp.replace(dst)
"""

_SPLIT_DOWNLOAD_SCRIPT = """
import hashlib, json, sys, urllib.request
from pathlib import Path

urls = json.loads(sys.argv[1])
target_path = Path(sys.argv[2])
expected_sha = sys.argv[3]
target_path.parent.mkdir(parents=True, exist_ok=True)
tmp = target_path.with_suffix(target_path.suffix + ".part")
h = hashlib.sha256()
with tmp.open("wb") as out:
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": "latchbiobench"})
        with urllib.request.urlopen(req) as resp:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
if expected_sha and h.hexdigest() != expected_sha:
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"SHA-256 mismatch for {target_path}: expected {expected_sha}, got {h.hexdigest()}")
tmp.replace(target_path)
"""


async def provision_data_assets(
    assets: list[DataAsset],
    *,
    download_timeout: int = DEFAULT_DOWNLOAD_TIMEOUT,
) -> None:
    """Download and place ``DataAsset`` files into the active Inspect sandbox."""
    sbx = get_sandbox()
    for asset in assets:
        if asset.size_bytes >= _GB_BYTES:
            logger.warning(
                "Downloading %s (%.1f GB) into sandbox — this may take several minutes.",
                asset.target_path,
                asset.size_bytes / _GB_BYTES,
            )
        if asset.source == "huggingface":
            res = await sbx.exec(
                [
                    "python",
                    "-c",
                    _HF_DOWNLOAD_SCRIPT,
                    asset.repo_id,
                    asset.revision,
                    asset.rfilename,
                    asset.target_path,
                ],
                timeout=download_timeout,
            )
        elif asset.source in ("github_raw", "github_release"):
            res = await sbx.exec(
                [
                    "python3",
                    "-c",
                    _HTTP_DOWNLOAD_SCRIPT,
                    asset.url,
                    asset.target_path,
                    asset.sha256,
                ],
                timeout=download_timeout,
            )
        else:
            raise ValueError(f"Unsupported data asset source: {asset.source!r}")

        if not res.success:
            raise RuntimeError(
                f"Failed to provision {asset.target_path} ({asset.source}): {res.stderr}"
            )


async def provision_split_parts(
    parts: list[SplitPartAsset],
    *,
    download_timeout: int = DEFAULT_DOWNLOAD_TIMEOUT,
) -> None:
    """Download and reassemble split ``.part-NN`` assets inside the sandbox."""
    sbx = get_sandbox()
    for part in parts:
        res = await sbx.exec(
            [
                "python3",
                "-c",
                _SPLIT_DOWNLOAD_SCRIPT,
                json.dumps(list(part.part_urls)),
                part.target_path,
                part.sha256,
            ],
            timeout=download_timeout,
        )
        if not res.success:
            raise RuntimeError(
                f"Failed to assemble split asset {part.target_path}: {res.stderr}"
            )


@solver
def setup_sample_data(download_timeout: int = DEFAULT_DOWNLOAD_TIMEOUT) -> Solver:
    """Provision single-step data files (or initialize multistep state) in the sandbox."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sbx = get_sandbox()
        if state.metadata.get("is_multistep"):
            ms_config = state.metadata.get("multistep_config") or {}
            await sbx.exec(["mkdir", "-p", "/workspace/data", "/var/lib/multistep", "/etc/multistep"])
            await sbx.write_file(
                "/etc/multistep/config.json", json.dumps(ms_config, indent=2)
            )
            await sbx.write_file("/var/lib/multistep/eval_answer.json", "{}")
            return state

        assets = parse_data_assets(state.metadata.get("data_files"))
        split_parts = parse_split_parts(state.metadata.get("split_parts"))
        if assets:
            await provision_data_assets(assets, download_timeout=download_timeout)
        if split_parts:
            await provision_split_parts(split_parts, download_timeout=download_timeout)
        return state

    return solve  # type: ignore[return-value]


@solver
def multistep_aware_solver(
    step_agent: Agent | Solver,
    *,
    download_timeout: int = DEFAULT_DOWNLOAD_TIMEOUT,
) -> Solver:
    """Run ``step_agent`` once for single-step tasks or sequentially for multistep tasks.

    For multistep tasks (``peptide_discovery_txbench``, ``cvdbench``), each step
    releases its own ``steps[k].data_files`` into ``/workspace/data`` right before
    that step starts, updates ``/var/lib/multistep/current_step``, and appends the
    step's instruction as a new user turn so the agent cannot see future steps' data.
    """
    sig = inspect.signature(step_agent)
    positional_params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(positional_params) == 1:
        inner_solver: Solver = as_solver(step_agent)  # type: ignore[arg-type]
    else:
        inner_solver = step_agent  # type: ignore[assignment]

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not state.metadata.get("is_multistep"):
            return await inner_solver(state, generate)

        steps: list[dict[str, Any]] = list(state.metadata.get("steps") or [])
        if not steps:
            return await inner_solver(state, generate)

        sbx = get_sandbox()
        for step in steps:
            idx = int(step["index"])
            await sbx.write_file("/var/lib/multistep/current_step", f"{idx}\n")

            step_assets = parse_data_assets(step.get("data_files"))
            if step_assets:
                await provision_data_assets(
                    step_assets, download_timeout=download_timeout
                )

            if idx > 0:
                released_list = "\n".join(
                    f"- {a.target_path}" for a in step_assets
                )
                release_note = (
                    f"\n\nNewly released files for Step {idx}:\n{released_list}"
                    if released_list
                    else ""
                )
                step_prompt = (
                    f"{step['instruction'].strip()}"
                    f"{release_note}"
                    f"{MULTISTEP_STEP_INSTRUCTIONS}"
                )
                state.messages.append(ChatMessageUser(content=step_prompt))
                state.completed = False

            state = await inner_solver(state, generate)

        return state

    return solve  # type: ignore[return-value]
