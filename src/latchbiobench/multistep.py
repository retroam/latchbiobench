"""Data provisioning and multistep orchestration for LatchBioBench sandboxes."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import os
import re
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from inspect_ai.agent import Agent, as_solver
from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox as get_sandbox
from inspect_ai.util import suspend_working_limit
from inspect_evals_utils.huggingface import hf_hub_download

from latchbiobench.data_manifest import (
    DataAsset,
    SplitPartAsset,
    parse_data_assets,
    parse_split_parts,
)
from latchbiobench.prompts import multistep_step_instructions

logger = logging.getLogger(__name__)

DEFAULT_DOWNLOAD_TIMEOUT = 6000
_GB_BYTES = 1024**3
_CHUNK_SIZE = 1024 * 1024
_DEFAULT_SOCKET_TIMEOUT = 120.0

MULTISTEP_SUBMISSIONS_STORE_KEY = "latchbiobench:multistep_submissions"
MULTISTEP_STATUS_STORE_KEY = "latchbiobench:multistep_status"
PROVISIONING_ELAPSED_STORE_KEY = "latchbiobench:provisioning_elapsed_s"

_MULTISTEP_ANSWER_PATH = "/var/lib/multistep/eval_answer.json"
_MULTISTEP_CURRENT_STEP_PATH = "/var/lib/multistep/current_step"
_MULTISTEP_CONFIG_PATH = "/etc/multistep/config.json"


def _get_host_cache_dir() -> Path:
    """Return a writable host cache directory for trusted data provisioning."""
    env_dir = os.environ.get("LATCHBIOBENCH_CACHE_DIR")
    candidates = [
        Path(env_dir) if env_dir else Path.home() / ".cache" / "latchbiobench",
        Path(tempfile.gettempdir()) / "latchbiobench-cache",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.mkdtemp(prefix="latchbiobench-cache-"))


def _download_hf_to_host(asset: DataAsset) -> Path:
    """Download a pinned HuggingFace dataset file onto the trusted host."""
    cached = hf_hub_download(
        repo_id=asset.repo_id,
        repo_type="dataset",
        filename=asset.rfilename,
        revision=asset.revision,
    )
    return Path(cached)


def _download_http_to_host(
    url: str,
    expected_sha: str,
    *,
    socket_timeout: float | None = None,
) -> Path:
    """Stream-download an HTTP(S) asset to the host cache with SHA-256 verification."""
    cache_dir = _get_host_cache_dir()
    cache_name = (
        f"sha256_{expected_sha}"
        if expected_sha
        else f"url_{hashlib.sha256(url.encode('utf-8')).hexdigest()}"
    )
    dst = cache_dir / cache_name
    if dst.is_file():
        return dst

    fd, tmp_str = tempfile.mkstemp(dir=cache_dir, prefix=f".{cache_name}.", suffix=".part")
    tmp = Path(tmp_str)
    req = urllib.request.Request(url, headers={"User-Agent": "latchbiobench"})
    effective_timeout = (
        min(socket_timeout, _DEFAULT_SOCKET_TIMEOUT)
        if socket_timeout is not None
        else _DEFAULT_SOCKET_TIMEOUT
    )
    h = hashlib.sha256()
    try:
        with (
            urllib.request.urlopen(req, timeout=effective_timeout) as resp,
            os.fdopen(fd, "wb") as out,
        ):
            while True:
                chunk = resp.read(_CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
        if expected_sha and h.hexdigest() != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {url}: expected {expected_sha}, got {h.hexdigest()}"
            )
        os.replace(tmp, dst)
        return dst
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _download_split_parts_to_host(
    part: SplitPartAsset,
    *,
    socket_timeout: float | None = None,
) -> Path:
    """Stream-download and reassemble ``.part-NN`` files on the host with SHA-256 check."""
    cache_dir = _get_host_cache_dir()
    cache_name = (
        f"sha256_{part.sha256}"
        if part.sha256
        else f"split_{hashlib.sha256(json.dumps(list(part.part_urls)).encode('utf-8')).hexdigest()}"
    )
    dst = cache_dir / cache_name
    if dst.is_file():
        return dst

    fd, tmp_str = tempfile.mkstemp(dir=cache_dir, prefix=f".{cache_name}.", suffix=".part")
    tmp = Path(tmp_str)
    effective_timeout = (
        min(socket_timeout, _DEFAULT_SOCKET_TIMEOUT)
        if socket_timeout is not None
        else _DEFAULT_SOCKET_TIMEOUT
    )
    h = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out:
            for url in part.part_urls:
                req = urllib.request.Request(url, headers={"User-Agent": "latchbiobench"})
                with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                    while True:
                        chunk = resp.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
        if part.sha256 and h.hexdigest() != part.sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {part.target_path}: "
                f"expected {part.sha256}, got {h.hexdigest()}"
            )
        os.replace(tmp, dst)
        return dst
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


async def _resolve_docker_container(sbx: Any) -> str | None:
    """Return the Docker container name if ``sbx`` is a Docker sandbox, else ``None``."""
    conn_fn: Any = getattr(sbx, "connection", None)
    if not callable(conn_fn):
        return None
    try:
        maybe_conn = conn_fn()
        if not inspect.isawaitable(maybe_conn):
            return None
        conn = await maybe_conn
    except (NotImplementedError, ConnectionError, AttributeError, TypeError):
        return None
    if (
        getattr(conn, "type", None) == "docker"
        and isinstance(getattr(conn, "container", None), str)
        and conn.container
    ):
        return conn.container
    return None


async def _is_modal_sandbox(sbx: Any) -> bool:
    """Return whether ``sbx`` is a Modal sandbox (has fast direct cloud internet)."""
    if type(sbx).__name__ == "ModalSandboxEnvironment":
        return True
    conn_fn: Any = getattr(sbx, "connection", None)
    if callable(conn_fn):
        try:
            maybe_conn = conn_fn()
            if inspect.isawaitable(maybe_conn):
                conn = await maybe_conn
                if getattr(conn, "type", None) == "modal":
                    return True
        except Exception:
            pass
    return False


_SANDBOX_HF_DOWNLOAD = (
    "import shutil, sys; from pathlib import Path; "
    "from huggingface_hub import hf_hub_download; "
    "repo_id, rev, rf, dst_s = sys.argv[1:5]; "
    "cached = hf_hub_download(repo_id=repo_id, repo_type='dataset', filename=rf, revision=rev); "
    "dst = Path(dst_s); dst.parent.mkdir(parents=True, exist_ok=True); "
    "shutil.copyfile(cached, dst)"
)

_SANDBOX_HTTP_DOWNLOAD = (
    "import hashlib, sys, urllib.request; from pathlib import Path; "
    "url, dst_s, sha = sys.argv[1:4]; dst = Path(dst_s); dst.parent.mkdir(parents=True, exist_ok=True); "
    "tmp = dst.with_suffix(dst.suffix + '.part'); h = hashlib.sha256(); "
    "req = urllib.request.Request(url, headers={'User-Agent': 'latchbiobench'}); "
    "resp = urllib.request.urlopen(req); "
    "out = tmp.open('wb'); "
    "[ (out.write(c), h.update(c)) for c in iter(lambda: resp.read(1048576), b'') ]; "
    "out.close(); resp.close(); "
    "assert (not sha) or h.hexdigest() == sha, f'sha mismatch {h.hexdigest()} != {sha}'; "
    "tmp.replace(dst)"
)

_SANDBOX_SPLIT_DOWNLOAD = (
    "import hashlib, json, sys, urllib.request; from pathlib import Path; "
    "urls = json.loads(sys.argv[1]); dst = Path(sys.argv[2]); sha = sys.argv[3]; "
    "dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_suffix(dst.suffix + '.part'); "
    "h = hashlib.sha256(); out = tmp.open('wb'); "
    "[(lambda resp: ([ (out.write(c), h.update(c)) for c in iter(lambda: resp.read(1048576), b'') ], resp.close()))(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'latchbiobench'}))) for u in urls]; "
    "out.close(); "
    "assert (not sha) or h.hexdigest() == sha, f'sha mismatch {h.hexdigest()} != {sha}'; "
    "tmp.replace(dst)"
)


async def _copy_host_file_to_sandbox(
    sbx: Any,
    host_path: Path,
    target_path: str,
    *,
    copy_timeout: float | None = None,
) -> None:
    """Copy a verified host file into the active sandbox without container internet access.

    For Docker sandboxes, streams the open file directly into ``docker exec -i``
    in O(1) memory, preserving the container's default user and working directory
    and renaming atomically into place. Falls back to ``sbx.write_file()`` for
    local or mocked sandboxes.
    """
    container = await _resolve_docker_container(sbx)
    parent = PurePosixPath(target_path).parent.as_posix()
    if parent not in ("", ".") and parent.rstrip("/"):
        mkdir_timeout = max(1, int(copy_timeout)) if copy_timeout is not None else None
        mkdir_res = await sbx.exec(["/bin/mkdir", "-p", parent], timeout=mkdir_timeout)
        if not mkdir_res.success:
            raise RuntimeError(
                f"Failed to create directory {parent!r} in sandbox: {mkdir_res.stderr}"
            )

    if container is not None:
        with host_path.open("rb") as src_file:
            proc = await asyncio.create_subprocess_exec(
                "docker",
                "exec",
                "-i",
                container,
                "/bin/sh",
                "-c",
                'set -e; PATH=/usr/sbin:/usr/bin:/sbin:/bin; tmp="$1.part"; cat > "$tmp" && mv "$tmp" "$1"',
                "_",
                target_path,
                stdin=src_file,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=copy_timeout)
            except TimeoutError:
                proc.kill()
                await proc.wait()
                raise
        if proc.returncode != 0:
            err = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Failed to copy {host_path} into container {container}:{target_path}: {err}"
            )
        return

    payload = await asyncio.to_thread(host_path.read_bytes)
    await sbx.write_file(target_path, payload)


async def provision_data_assets(
    assets: list[DataAsset],
    *,
    download_timeout: float = DEFAULT_DOWNLOAD_TIMEOUT,
) -> None:
    """Download ``DataAsset`` files on the trusted host (or directly in Modal) into the sandbox.

    Runs under ``suspend_working_limit()`` so download and copy time does not
    consume the agent's solving time budget.
    """
    if not assets:
        return
    if download_timeout <= 0:
        raise TimeoutError("Download/provisioning timeout budget exhausted.")

    sbx = get_sandbox()
    use_modal_direct = await _is_modal_sandbox(sbx)
    deadline = time.monotonic() + download_timeout
    with suspend_working_limit():
        async with asyncio.timeout(download_timeout):
            for asset in assets:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Provisioning timed out before downloading {asset.target_path}"
                    )
                if use_modal_direct:
                    exec_timeout = max(30, int(remaining))
                    if asset.source == "huggingface":
                        res = await sbx.exec(
                            [
                                "python3",
                                "-I",
                                "-c",
                                _SANDBOX_HF_DOWNLOAD,
                                asset.repo_id,
                                asset.revision,
                                asset.rfilename,
                                asset.target_path,
                            ],
                            timeout=exec_timeout,
                        )
                    elif asset.source in ("github_raw", "github_release"):
                        res = await sbx.exec(
                            [
                                "python3",
                                "-I",
                                "-c",
                                _SANDBOX_HTTP_DOWNLOAD,
                                asset.url,
                                asset.target_path,
                                asset.sha256,
                            ],
                            timeout=exec_timeout,
                        )
                    else:
                        raise ValueError(f"Unsupported data asset source: {asset.source!r}")
                    if res.success:
                        continue
                    logger.info(
                        "Direct Modal download unavailable for %s (%s); falling back to "
                        "host-side download and sandbox copy.",
                        asset.target_path,
                        (res.stderr or "").strip().splitlines()[-1]
                        if (res.stderr or "").strip()
                        else f"exit {res.returncode}",
                    )
                    use_modal_direct = False

                if asset.size_bytes >= _GB_BYTES:
                    logger.warning(
                        "Downloading %s (%.1f GB) on host for sandbox — this may take several minutes.",
                        asset.target_path,
                        asset.size_bytes / _GB_BYTES,
                    )
                if asset.source == "huggingface":
                    host_path = await asyncio.to_thread(_download_hf_to_host, asset)
                elif asset.source in ("github_raw", "github_release"):
                    host_path = await asyncio.to_thread(
                        _download_http_to_host,
                        asset.url,
                        asset.sha256,
                        socket_timeout=remaining,
                    )
                else:
                    raise ValueError(f"Unsupported data asset source: {asset.source!r}")

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Provisioning timed out before copying {asset.target_path}")
                await _copy_host_file_to_sandbox(
                    sbx, host_path, asset.target_path, copy_timeout=remaining
                )


async def provision_split_parts(
    parts: list[SplitPartAsset],
    *,
    download_timeout: float = DEFAULT_DOWNLOAD_TIMEOUT,
) -> None:
    """Download and reassemble split ``.part-NN`` assets into the sandbox.

    Runs under ``suspend_working_limit()`` so download and reassembly time does
    not consume the agent's solving time budget.
    """
    if not parts:
        return
    if download_timeout <= 0:
        raise TimeoutError("Download/provisioning timeout budget exhausted.")

    sbx = get_sandbox()
    use_modal_direct = await _is_modal_sandbox(sbx)
    deadline = time.monotonic() + download_timeout
    with suspend_working_limit():
        async with asyncio.timeout(download_timeout):
            for part in parts:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Provisioning timed out before downloading {part.target_path}"
                    )
                if use_modal_direct:
                    res = await sbx.exec(
                        [
                            "python3",
                            "-I",
                            "-c",
                            _SANDBOX_SPLIT_DOWNLOAD,
                            json.dumps(list(part.part_urls)),
                            part.target_path,
                            part.sha256,
                        ],
                        timeout=max(60, int(remaining)),
                    )
                    if res.success:
                        continue
                    logger.info(
                        "Direct Modal split-part download unavailable for %s (%s); falling back "
                        "to host-side download and sandbox copy.",
                        part.target_path,
                        (res.stderr or "").strip().splitlines()[-1]
                        if (res.stderr or "").strip()
                        else f"exit {res.returncode}",
                    )
                    use_modal_direct = False

                host_path = await asyncio.to_thread(
                    _download_split_parts_to_host,
                    part,
                    socket_timeout=remaining,
                )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Provisioning timed out before copying {part.target_path}")
                await _copy_host_file_to_sandbox(
                    sbx, host_path, part.target_path, copy_timeout=remaining
                )


def _remaining_provisioning_budget(state: TaskState, download_timeout: float) -> float:
    elapsed = float(state.store.get(PROVISIONING_ELAPSED_STORE_KEY, 0.0) or 0.0)
    return download_timeout - elapsed


def _record_provisioning_elapsed(state: TaskState, duration: float) -> None:
    prev = float(state.store.get(PROVISIONING_ELAPSED_STORE_KEY, 0.0) or 0.0)
    state.store.set(PROVISIONING_ELAPSED_STORE_KEY, prev + max(0.0, duration))


def _is_non_empty_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def _validate_step_submission(
    raw_answers: Any,
    step_idx: int,
    allowed_fields: Sequence[str] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and normalize one step's submission from ``eval_answer.json``."""
    if not isinstance(raw_answers, dict):
        return None, f"{_MULTISTEP_ANSWER_PATH} does not contain a JSON object"

    step_key = f"step_{step_idx}"
    entry = raw_answers.get(step_key)
    if entry is None:
        return None, f"no submission recorded for {step_key}"
    if not isinstance(entry, dict):
        return None, f"submission for {step_key} is not a JSON object"

    if allowed_fields:
        allowed_set = set(allowed_fields)
        unknown = [str(k) for k in entry if k not in allowed_set]
        if unknown:
            return (
                None,
                f"submission for {step_key} has unknown field(s): {', '.join(unknown)}",
            )

    normalized: dict[str, Any] = {}
    for field, value in entry.items():
        if isinstance(value, str):
            stripped = value.strip()
            normalized[str(field)] = stripped or None
        else:
            normalized[str(field)] = copy.deepcopy(value)

    if not any(_is_non_empty_value(v) for v in normalized.values()):
        return None, f"submission for {step_key} has no non-empty answer fields"

    return normalized, None


async def _capture_step_submission(
    sbx: Any,
    step_idx: int,
    *,
    allowed_fields: Sequence[str] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Read and validate step ``step_idx``'s submission from the sandbox."""
    try:
        contents = await sbx.read_file(_MULTISTEP_ANSWER_PATH)
    except (FileNotFoundError, PermissionError, OSError) as exc:
        return None, f"{_MULTISTEP_ANSWER_PATH} could not be read: {exc}"

    if contents is None:
        return None, f"{_MULTISTEP_ANSWER_PATH} is empty"
    if isinstance(contents, bytes):
        contents = contents.decode("utf-8", errors="replace")

    try:
        parsed = json.loads(contents)
    except json.JSONDecodeError as exc:
        return None, f"{_MULTISTEP_ANSWER_PATH} is not valid JSON: {exc}"

    return _validate_step_submission(parsed, step_idx, allowed_fields)


async def _close_open_step(sbx: Any) -> None:
    """Remove ``current_step`` in the sandbox so no further step accepts submissions."""
    await sbx.exec(["rm", "-f", _MULTISTEP_CURRENT_STEP_PATH])


def _step_visible_answer_fields(
    ms_config: dict[str, Any],
    steps: Sequence[dict[str, Any]],
    current_step_idx: int,
) -> list[str]:
    """Return only the answer fields unlocked up through ``current_step_idx``.

    Prevents Step 0 from leaking future steps' schema via ``/etc/multistep/config.json``.
    A field's unlock step is the earliest step whose explicit ``answer_fields`` list
    or instruction text references it; fields not mentioned in any step instruction
    (for example in minimal synthetic test fixtures) remain visible from step 0.
    """
    raw_fields = ms_config.get("answer_fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        return []
    all_fields = [str(f) for f in raw_fields]
    if not steps:
        return all_fields

    first_step_by_field: dict[str, int] = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        step_idx = int(step.get("index", 0))
        explicit = step.get("answer_fields")
        if isinstance(explicit, list) and explicit:
            for fname in explicit:
                key = str(fname)
                if key not in first_step_by_field or step_idx < first_step_by_field[key]:
                    first_step_by_field[key] = step_idx
            continue
        instruction = str(step.get("instruction") or "")
        if not instruction:
            continue
        for fname in all_fields:
            if fname in first_step_by_field and first_step_by_field[fname] <= step_idx:
                continue
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(fname)}(?![A-Za-z0-9_])", instruction):
                first_step_by_field[fname] = step_idx

    return [fname for fname in all_fields if first_step_by_field.get(fname, 0) <= current_step_idx]


def _step_visible_multistep_config(
    ms_config: dict[str, Any],
    steps: Sequence[dict[str, Any]],
    current_step_idx: int,
) -> dict[str, Any]:
    """Build a step-scoped ``/etc/multistep/config.json`` exposing only steps ``0..current_step_idx``."""
    visible_cfg = copy.deepcopy(ms_config)
    visible_cfg["answer_fields"] = _step_visible_answer_fields(ms_config, steps, current_step_idx)
    return visible_cfg


@solver
def setup_sample_data(download_timeout: float = DEFAULT_DOWNLOAD_TIMEOUT) -> Solver:
    """Provision single-step data files (or initialize multistep state) in the sandbox.

    All setup and data provisioning runs under ``suspend_working_limit()`` so
    download time is budgeted separately via ``download_timeout`` rather than
    consuming the agent's solving budget.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sbx = get_sandbox()
        with suspend_working_limit():
            if state.metadata.get("is_multistep"):
                ms_config = state.metadata.get("multistep_config") or {}
                steps = list(state.metadata.get("steps") or [])
                initial_cfg = _step_visible_multistep_config(ms_config, steps, 0)
                await sbx.exec(
                    ["mkdir", "-p", "/workspace/data", "/var/lib/multistep", "/etc/multistep"]
                )
                await sbx.write_file(_MULTISTEP_CONFIG_PATH, json.dumps(initial_cfg, indent=2))
                await sbx.write_file(_MULTISTEP_ANSWER_PATH, "{}")
                state.store.set(MULTISTEP_SUBMISSIONS_STORE_KEY, {})
                state.store.set(
                    MULTISTEP_STATUS_STORE_KEY,
                    {
                        "expected_steps": len(steps),
                        "completed_steps": [],
                        "terminated_early": False,
                        "missing_step": None,
                        "termination_reason": None,
                    },
                )
                return state

            assets = parse_data_assets(state.metadata.get("data_files"))
            split_parts = parse_split_parts(state.metadata.get("split_parts"))
            if assets or split_parts:
                remaining = _remaining_provisioning_budget(state, download_timeout)
                if remaining <= 0:
                    raise TimeoutError(
                        f"Download/provisioning timeout budget ({download_timeout}s) exhausted."
                    )
                t0 = time.monotonic()
                try:
                    async with asyncio.timeout(remaining):
                        if assets:
                            await provision_data_assets(assets, download_timeout=remaining)
                        if split_parts:
                            rem_after = max(0.0, remaining - (time.monotonic() - t0))
                            if rem_after <= 0:
                                raise TimeoutError(
                                    f"Download/provisioning timeout budget ({download_timeout}s) exhausted."
                                )
                            await provision_split_parts(split_parts, download_timeout=rem_after)
                finally:
                    _record_provisioning_elapsed(state, time.monotonic() - t0)
        return state

    return solve  # type: ignore[return-value]


@solver
def multistep_aware_solver(
    step_agent: Agent | Solver,
    *,
    download_timeout: float = DEFAULT_DOWNLOAD_TIMEOUT,
    agent: str | None = None,
) -> Solver:
    """Run ``step_agent`` once for single-step tasks or sequentially for multistep tasks.

    For multistep tasks (``peptide_discovery_txbench``, ``cvdbench``), each step:
    1. Releases only that step's ``steps[k].data_files`` into ``/workspace/data``
       under ``suspend_working_limit()`` (budgeted via ``download_timeout``) and
       sets ``/var/lib/multistep/current_step``.
    2. Runs ``step_agent`` for the step.
    3. Validates and snapshots the accepted submission for ``step_<k>`` into
       evaluator-controlled ``state.store`` BEFORE releasing step ``k + 1``'s data.
       Already-recorded steps in evaluator state are immutable and cannot be
       overwritten by later steps.
    4. If a step ends without a valid submission, closes the open step, records
       early termination in ``state.store``, withholds all subsequent steps' data,
       and ends the sample cleanly.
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

    step_instructions = multistep_step_instructions(agent=agent)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not state.metadata.get("is_multistep"):
            return await inner_solver(state, generate)

        steps: list[dict[str, Any]] = list(state.metadata.get("steps") or [])
        if not steps:
            return await inner_solver(state, generate)

        sbx = get_sandbox()
        ms_config = state.metadata.get("multistep_config") or {}

        submissions: dict[str, dict[str, Any]] = {}
        completed_steps: list[int] = []
        status: dict[str, Any] = {
            "expected_steps": len(steps),
            "completed_steps": completed_steps,
            "terminated_early": False,
            "missing_step": None,
            "termination_reason": None,
        }
        state.store.set(MULTISTEP_SUBMISSIONS_STORE_KEY, copy.deepcopy(submissions))
        state.store.set(MULTISTEP_STATUS_STORE_KEY, copy.deepcopy(status))

        for step in steps:
            idx = int(step["index"])
            step_assets = parse_data_assets(step.get("data_files"))
            step_visible_cfg = _step_visible_multistep_config(ms_config, steps, idx)
            raw_allowed = step_visible_cfg.get("answer_fields")
            allowed_fields: list[str] | None = (
                [str(f) for f in raw_allowed]
                if isinstance(raw_allowed, list) and raw_allowed
                else None
            )

            with suspend_working_limit():
                await sbx.write_file(_MULTISTEP_CONFIG_PATH, json.dumps(step_visible_cfg, indent=2))
                await sbx.write_file(_MULTISTEP_CURRENT_STEP_PATH, f"{idx}\n")
                if step_assets:
                    remaining = _remaining_provisioning_budget(state, download_timeout)
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Download/provisioning timeout budget ({download_timeout}s) "
                            f"exhausted before releasing step {idx} data."
                        )
                    t0 = time.monotonic()
                    try:
                        async with asyncio.timeout(remaining):
                            await provision_data_assets(step_assets, download_timeout=remaining)
                    finally:
                        _record_provisioning_elapsed(state, time.monotonic() - t0)

            if idx > 0:
                released_list = "\n".join(f"- {a.target_path}" for a in step_assets)
                release_note = (
                    f"\n\nNewly released files for Step {idx}:\n{released_list}"
                    if released_list
                    else ""
                )
                step_prompt = f"{step['instruction'].strip()}{release_note}{step_instructions}"
                state.messages.append(ChatMessageUser(content=step_prompt))
                state.completed = False

            state = await inner_solver(state, generate)

            with suspend_working_limit():
                step_answer, validation_error = await _capture_step_submission(
                    sbx, idx, allowed_fields=allowed_fields
                )

            if step_answer is None:
                with suspend_working_limit():
                    await _close_open_step(sbx)
                status["terminated_early"] = True
                status["missing_step"] = idx
                status["termination_reason"] = (
                    f"Step {idx} ended without a valid submission: {validation_error}"
                )
                state.store.set(MULTISTEP_SUBMISSIONS_STORE_KEY, copy.deepcopy(submissions))
                state.store.set(MULTISTEP_STATUS_STORE_KEY, copy.deepcopy(status))
                state.completed = True
                return state

            step_key = f"step_{idx}"
            if step_key not in submissions:
                submissions[step_key] = copy.deepcopy(step_answer)
                completed_steps.append(idx)
            state.store.set(MULTISTEP_SUBMISSIONS_STORE_KEY, copy.deepcopy(submissions))
            state.store.set(MULTISTEP_STATUS_STORE_KEY, copy.deepcopy(status))

        with suspend_working_limit():
            await _close_open_step(sbx)
        return state

    return solve  # type: ignore[return-value]


__all__ = [
    "DEFAULT_DOWNLOAD_TIMEOUT",
    "MULTISTEP_STATUS_STORE_KEY",
    "MULTISTEP_SUBMISSIONS_STORE_KEY",
    "PROVISIONING_ELAPSED_STORE_KEY",
    "multistep_aware_solver",
    "provision_data_assets",
    "provision_split_parts",
    "setup_sample_data",
]
