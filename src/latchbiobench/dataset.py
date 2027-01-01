"""Dataset loading, filtering, and Inspect Sample construction for LatchBioBench."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, Literal

from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.util import SandboxEnvironmentType

from latchbiobench.data_manifest import (
    MANIFEST_PATH,
    TASKS_DIR,
    get_sandbox_compose_path,
    load_manifest,
)
from latchbiobench.prompts import (
    harbor_single_step_reminder,
    multistep_step_instructions,
    single_step_instructions,
    strip_upstream_completion_signal,
    strip_upstream_eval_answer_tags,
)

TOTAL_PUBLIC_TASKS = 59
LARGE_SPLIT_TASK_IDS = frozenset({"stibacterialbench__eval-240730"})
ESTIMATED_SPLIT_TASK_BYTES: dict[str, int] = {
    "stibacterialbench__eval-240730": 4_900_000_000,
}
_MB_BYTES = 1_000_000


class LatchBioBenchmark(StrEnum):
    """All 13 publicly runnable LatchBio sub-benchmarks (excluding scBench)."""

    spatialbench = "spatialbench"
    txbench_pp = "txbench_pp"
    variantbench = "variantbench"
    metagenomicsbench = "metagenomicsbench"
    biosecbench_optimization_protein = "biosecbench_optimization_protein"
    viralstibench = "viralstibench"
    proteomicsbench_bottom_up = "proteomicsbench_bottom_up"
    stibacterialbench = "stibacterialbench"
    oligodesignbench = "oligodesignbench"
    autoimmunitybench = "autoimmunitybench"
    dietbench = "dietbench"
    peptide_discovery_txbench = "peptide_discovery_txbench"
    cvdbench = "cvdbench"


class LatchBioTier(StrEnum):
    """Execution and grading tiers across LatchBioBench."""

    tier1_json = "tier1_json"
    tier2_deterministic = "tier2_deterministic"
    tier2_rubric = "tier2_rubric"
    tier2_multistep = "tier2_multistep"


def _as_list(values: str | Enum | Sequence[str | Enum] | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, Enum):
        return [str(values.value)]
    if isinstance(values, str):
        return [values]
    return [str(v.value) if isinstance(v, Enum) else str(v) for v in values]


def _normalize_benchmark_name(raw: str) -> LatchBioBenchmark:
    normalized = raw.strip().lower().replace("-", "_")
    return LatchBioBenchmark(normalized)


def _normalize_tier_name(raw: str) -> LatchBioTier:
    normalized = raw.strip().lower().replace("-", "_")
    return LatchBioTier(normalized)


def load_task_record(task_path: Path) -> dict[str, Any]:
    """Load and validate one normalized LatchBioBench task JSON file."""
    raw = json.loads(task_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {task_path}, got {type(raw).__name__}")
    return raw


def estimate_task_data_bytes(record: dict[str, Any]) -> int:
    """Return the known/estimated total data download size in bytes for a task record.

    Sums recorded ``size_bytes`` across top-level ``data_files`` and per-step
    ``steps[*].data_files``, and adds the known reassembled size estimate for
    split-part tasks (such as ``stibacterialbench__eval-240730``). Tasks whose
    manifest entries omit ``size_bytes`` (non-split Harbor tasks) return ``0``.
    """
    total = 0
    for entry in record.get("data_files") or []:
        total += int(entry.get("size_bytes", 0) or 0)
    for step in record.get("steps") or []:
        for entry in step.get("data_files") or []:
            total += int(entry.get("size_bytes", 0) or 0)
    task_id = str(record.get("id", ""))
    if record.get("split_parts") or task_id in ESTIMATED_SPLIT_TASK_BYTES:
        total += ESTIMATED_SPLIT_TASK_BYTES.get(task_id, 0)
    return total


def _build_tier1_prompt(record: dict[str, Any], *, agent: str | None = None) -> str:
    task_text = strip_upstream_eval_answer_tags(str(record["task"]).strip())
    data_files = record.get("data_files") or []
    contextual_data: list[dict[str, str]] = []
    file_names: list[str] = []

    for entry in data_files:
        uri = str(entry.get("latch_uri", ""))
        fname = str(entry["target_path"])
        file_names.append(fname)
        node_id = re.sub(r"^latch:///?|\.(?:node|h5ad|csv)$", "", uri) if uri else fname
        contextual_data.append(
            {
                "type": "File",
                "path": uri or fname,
                "local_path": fname,
                "id": node_id,
            }
        )

    if contextual_data:
        file_list = "\n".join(f"- {f}" for f in file_names)
        file_section = (
            "\n\nThe following data files are available in your current working directory:\n"
            f"{file_list}\n\nUse these local filenames to access the data.\n"
        )
        task_text += (
            "\n\nHere is the context of the selected nodes the user would like to use: "
            f"{file_section}"
            f"<ContextualNodeData>{json.dumps(contextual_data)}</ContextualNodeData>"
        )

    answer_file = str(record.get("answer_file", "eval_answer.json"))
    return task_text + single_step_instructions(answer_file, agent=agent)


def _build_harbor_prompt(record: dict[str, Any], *, agent: str | None = None) -> str:
    task_text = str(record["task"]).strip()
    if agent != "minisweagent":
        task_text = strip_upstream_completion_signal(task_text).strip()
    if record.get("is_multistep"):
        return task_text + multistep_step_instructions(agent=agent)
    answer_file = str(record.get("answer_file", "eval_answer.json"))
    if answer_file not in task_text:
        return task_text + single_step_instructions(answer_file, agent=agent)
    return task_text + harbor_single_step_reminder(answer_file, agent=agent)


def resolve_sandbox_spec(
    compose_path: Path,
    *,
    sandbox_provider: Literal["docker", "modal"] = "docker",
) -> SandboxEnvironmentType:
    """Return the Inspect sandbox spec for ``compose_path`` and ``sandbox_provider``.

    All compose profiles unconditionally enforce network isolation on both
    Docker (``network_mode: none``) and Modal (``x-modal.block_network: true``).
    """
    return (sandbox_provider, str(compose_path))


def record_to_sample(
    record: dict[str, Any],
    *,
    use_per_benchmark_sandbox: bool = True,
    sandbox_provider: Literal["docker", "modal"] = "docker",
    agent: str | None = None,
) -> Sample:
    """Convert one normalized LatchBioBench task record into an Inspect Sample."""
    sample_id = str(record["id"])
    fmt = str(record.get("format", "json_eval"))
    prompt_text = (
        _build_tier1_prompt(record, agent=agent)
        if fmt == "json_eval"
        else _build_harbor_prompt(record, agent=agent)
    )

    sandbox_spec: SandboxEnvironmentType | None = None
    if use_per_benchmark_sandbox:
        profile = str(record.get("sandbox_profile", "tier1"))
        compose_path = get_sandbox_compose_path(profile)
        sandbox_spec = resolve_sandbox_spec(
            compose_path,
            sandbox_provider=sandbox_provider,
        )

    return Sample(
        id=sample_id,
        input=prompt_text,
        target="structured_json_answer",
        sandbox=sandbox_spec,
        metadata={
            "id": sample_id,
            "upstream_id": record.get("upstream_id"),
            "benchmark": record.get("benchmark"),
            "tier": record.get("tier"),
            "format": fmt,
            "upstream_repo": record.get("upstream_repo"),
            "upstream_commit": record.get("upstream_commit"),
            "is_multistep": bool(record.get("is_multistep", False)),
            "uses_rubric": bool(record.get("uses_rubric", False)),
            "grader_types": record.get("grader_types", []),
            "sandbox_profile": record.get("sandbox_profile", "tier1"),
            "sandbox_network_allowed": False,
            "docker_image": record.get("docker_image"),
            "workdir": record.get("workdir", "/workspace"),
            "data_dir": record.get("data_dir", "/workspace/data"),
            "answer_file": record.get("answer_file", "eval_answer.json"),
            "data_files": record.get("data_files", []),
            "split_parts": record.get("split_parts", []),
            "estimated_data_size_bytes": estimate_task_data_bytes(record),
            "multistep_config": record.get("multistep_config"),
            "steps": record.get("steps", []),
            "grader": record.get("grader"),
            "graders": record.get("graders"),
            "scoring": record.get("scoring"),
            "upstream_metadata": record.get("metadata", {}),
        },
    )


def load_latchbiobench_dataset(
    *,
    benchmarks: LatchBioBenchmark | str | Sequence[LatchBioBenchmark | str] | None = None,
    tiers: LatchBioTier | str | Sequence[LatchBioTier | str] | None = None,
    include_rubric: bool = True,
    include_multistep: bool = True,
    include_large_files: bool = True,
    max_data_size_mb: float | None = None,
    agent: str | None = None,
    use_per_benchmark_sandbox: bool = True,
    sandbox_provider: Literal["docker", "modal"] = "docker",
    shuffle: bool = True,
    seed: int = 42,
    tasks_dir: Path = TASKS_DIR,
) -> MemoryDataset:
    """Load and filter LatchBioBench tasks into an Inspect ``MemoryDataset``.

    Args:
        benchmarks: Optional sub-benchmark filter (single name or sequence).
        tiers: Optional tier filter (single tier or sequence).
        include_rubric: Include LLM-rubric tasks.
        include_multistep: Include multistep sequential tasks.
        include_large_files: Include the split-file genomic task
            ``stibacterialbench__eval-240730`` (~4.9 GB reassembled FASTQs).
            Note that some single-file Tier 1 HuggingFace tasks exceed 9 GB
            regardless of this flag; use ``max_data_size_mb`` to cap download
            size for smoke runs.
        max_data_size_mb: Optional maximum known/estimated task data download
            size in megabytes (decimal MB, ``1_000_000`` bytes). Tasks whose
            recorded ``size_bytes`` (or split-file size estimate) exceed this
            limit are excluded. Useful for lightweight smoke runs.
        agent: Optional agent harness name used to tailor submission
            instructions in sample prompts.
        use_per_benchmark_sandbox: Attach per-benchmark compose sandboxes.
        sandbox_provider: Sandbox backend (``"docker"`` or ``"modal"``).
        shuffle: Whether to shuffle sample order.
        seed: Random seed when ``shuffle=True``.
        tasks_dir: Directory containing normalized task JSON files.
    """
    if max_data_size_mb is not None and max_data_size_mb < 0:
        raise ValueError(f"max_data_size_mb must be non-negative, got {max_data_size_mb!r}")

    requested_benchmarks = (
        {_normalize_benchmark_name(v) for v in _as_list(benchmarks)}
        if benchmarks is not None
        else set()
    )
    requested_tiers = (
        {_normalize_tier_name(v) for v in _as_list(tiers)} if tiers is not None else set()
    )
    max_data_bytes = max_data_size_mb * _MB_BYTES if max_data_size_mb is not None else None

    manifest = load_manifest()
    records: list[dict[str, Any]] = []
    for entry in manifest["tasks"]:
        bench = LatchBioBenchmark(entry["benchmark"])
        tier = LatchBioTier(entry["tier"])
        if requested_benchmarks and bench not in requested_benchmarks:
            continue
        if requested_tiers and tier not in requested_tiers:
            continue
        if not include_rubric and entry.get("uses_rubric"):
            continue
        if not include_multistep and entry.get("is_multistep"):
            continue
        if not include_large_files and entry["id"] in LARGE_SPLIT_TASK_IDS:
            continue

        rel_path = str(entry["path"]).removeprefix("tasks/")
        task_path = tasks_dir / rel_path
        record = load_task_record(task_path)
        if max_data_bytes is not None and estimate_task_data_bytes(record) > max_data_bytes:
            continue
        records.append(record)

    if not records:
        raise ValueError(
            "No LatchBioBench samples matched the requested filters. "
            "Try relaxing benchmarks/tiers/include_rubric/include_multistep/max_data_size_mb."
        )

    samples = [
        record_to_sample(
            rec,
            use_per_benchmark_sandbox=use_per_benchmark_sandbox,
            sandbox_provider=sandbox_provider,
            agent=agent,
        )
        for rec in records
    ]
    dataset = MemoryDataset(
        samples=samples,
        name="latchbiobench",
        location=str(MANIFEST_PATH),
    )
    if shuffle:
        dataset.shuffle(seed=seed)
    return dataset
