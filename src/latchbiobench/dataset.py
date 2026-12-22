"""Dataset loading, filtering, and Inspect Sample construction for LatchBioBench."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

from inspect_ai.dataset import MemoryDataset, Sample

from latchbiobench.data_manifest import (
    MANIFEST_PATH,
    TASKS_DIR,
    get_sandbox_compose_path,
    load_manifest,
)
from latchbiobench.prompts import (
    MULTISTEP_STEP_INSTRUCTIONS,
    single_step_instructions,
)

TOTAL_PUBLIC_TASKS = 59
LARGE_SPLIT_TASK_IDS = frozenset({"stibacterialbench__eval-240730"})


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


def _build_tier1_prompt(record: dict[str, Any]) -> str:
    task_text = str(record["task"]).strip()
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
    return task_text + single_step_instructions(answer_file)


def _build_harbor_prompt(record: dict[str, Any]) -> str:
    task_text = str(record["task"]).strip()
    if record.get("is_multistep"):
        return task_text + MULTISTEP_STEP_INSTRUCTIONS
    answer_file = str(record.get("answer_file", "eval_answer.json"))
    if answer_file not in task_text:
        return task_text + single_step_instructions(answer_file)
    return (
        task_text
        + f"\n\nMake sure your final JSON object is written to `{answer_file}` "
        "in `/workspace` before calling `submit()`."
    )


def record_to_sample(
    record: dict[str, Any],
    *,
    use_per_benchmark_sandbox: bool = True,
) -> Sample:
    """Convert one normalized LatchBioBench task record into an Inspect Sample."""
    sample_id = str(record["id"])
    fmt = str(record.get("format", "json_eval"))
    prompt_text = (
        _build_tier1_prompt(record)
        if fmt == "json_eval"
        else _build_harbor_prompt(record)
    )

    sandbox_spec: tuple[str, str] | None = None
    if use_per_benchmark_sandbox:
        profile = str(record.get("sandbox_profile", "tier1"))
        compose_path = get_sandbox_compose_path(profile)
        sandbox_spec = ("docker", str(compose_path))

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
            "docker_image": record.get("docker_image"),
            "workdir": record.get("workdir", "/workspace"),
            "data_dir": record.get("data_dir", "/workspace/data"),
            "answer_file": record.get("answer_file", "eval_answer.json"),
            "data_files": record.get("data_files", []),
            "split_parts": record.get("split_parts", []),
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
    use_per_benchmark_sandbox: bool = True,
    shuffle: bool = True,
    seed: int = 42,
    tasks_dir: Path = TASKS_DIR,
) -> MemoryDataset:
    """Load and filter LatchBioBench tasks into an Inspect ``MemoryDataset``."""
    requested_benchmarks = (
        {_normalize_benchmark_name(v) for v in _as_list(benchmarks)}
        if benchmarks is not None
        else set()
    )
    requested_tiers = (
        {_normalize_tier_name(v) for v in _as_list(tiers)}
        if tiers is not None
        else set()
    )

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
        records.append(load_task_record(task_path))

    if not records:
        raise ValueError(
            "No LatchBioBench samples matched the requested filters. "
            "Try relaxing benchmarks/tiers/include_rubric/include_multistep."
        )

    samples = [
        record_to_sample(rec, use_per_benchmark_sandbox=use_per_benchmark_sandbox)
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
