"""Structured task and Inspect submission dossier builders for LLM review."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from latchbiobench.data_manifest import DOCKER_DIR, MANIFEST_PATH, PACKAGE_DIR
from latchbiobench.dataset import estimate_task_data_bytes, record_to_sample
from latchbiobench.latchbiobench import build_gold_answer
from latchbiobench.review.rubric import TaskLintResult

DEFAULT_MAX_GRADER_CHARS = 24_000
DEFAULT_MAX_PROMPT_CHARS = 18_000
DEFAULT_MAX_FILE_CHARS = 10_000


def _format_bytes(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "unknown"
    if num_bytes >= 1_000_000_000:
        return f"{num_bytes / 1_000_000_000:.2f} GB"
    if num_bytes >= 1_000_000:
        return f"{num_bytes / 1_000_000:.1f} MB"
    if num_bytes >= 1_000:
        return f"{num_bytes / 1_000:.1f} KB"
    return f"{num_bytes} B"


def _summarize_file_list(entries: list[dict[str, Any]], *, max_per_dir: int = 8) -> list[str]:
    """Summarize data_files compactly, collapsing large image/slice directories."""
    by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        target = str(entry.get("target_path") or entry.get("filename") or "")
        parent = str(Path(target).parent) if "/" in target else "."
        by_dir[parent].append(entry)

    lines: list[str] = []
    for parent, items in by_dir.items():
        if len(items) <= max_per_dir:
            for item in items:
                target = str(item.get("target_path") or item.get("filename") or "")
                source = str(item.get("source") or "split_part")
                size = _format_bytes(int(item.get("size_bytes", 0) or 0))
                sha = "sha256=yes" if item.get("sha256") else "sha256=no"
                extra = f", parts={len(item['part_urls'])}" if item.get("part_urls") else ""
                lines.append(f"- `{target}` (source={source}, size={size}, {sha}{extra})")
        else:
            head = items[:3]
            tail = items[-2:]
            omitted = len(items) - len(head) - len(tail)
            for item in head:
                lines.append(f"- `{item.get('target_path')}` (source={item.get('source', '')})")
            lines.append(f"- ... ({omitted} more files under `{parent}`) ...")
            for item in tail:
                lines.append(f"- `{item.get('target_path')}` (source={item.get('source', '')})")
    return lines


def _truncate(text: str, max_chars: int, label: str) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [truncated {omitted} chars of {label}] ..."


def build_task_dossier(
    record: dict[str, Any],
    *,
    lint_result: TaskLintResult | None = None,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    max_grader_chars: int = DEFAULT_MAX_GRADER_CHARS,
) -> str:
    """Build a structured Markdown dossier for LLM pre-review of one LatchBioBench task."""
    task_id = str(record.get("id") or "<unknown>")
    est_bytes = estimate_task_data_bytes(record)

    sample_input = ""
    try:
        sample = record_to_sample(record, agent="react")
        sample_input = str(sample.input) if isinstance(sample.input, str) else ""
    except Exception as exc:
        sample_input = f"[ERROR rendering sample prompt: {exc}]"

    sections: list[str] = [
        f"# Task Dossier: `{task_id}`",
        "",
        "## Metadata",
        f"- **Benchmark:** `{record.get('benchmark')}`",
        f"- **Tier:** `{record.get('tier')}` | **Format:** `{record.get('format')}`",
        f"- **Upstream:** `{record.get('upstream_repo')}` @ `{record.get('upstream_commit')}` (`{record.get('upstream_path')}`)",
        f"- **Sandbox Profile:** `{record.get('sandbox_profile')}` | **Docker Image:** `{record.get('docker_image') or 'tier1 Dockerfile'}`",
        f"- **Workdir:** `{record.get('workdir', '/workspace')}` | **Data Dir:** `{record.get('data_dir', '/workspace/data')}`",
        f"- **Answer File:** `{record.get('answer_file', 'eval_answer.json')}`",
        f"- **Flags:** `is_multistep={bool(record.get('is_multistep'))}`, `uses_rubric={bool(record.get('uses_rubric'))}`, `grader_types={record.get('grader_types', [])}`",
        f"- **Estimated Provisioned Data Size:** {_format_bytes(est_bytes)}",
    ]

    upstream_meta = record.get("metadata")
    if isinstance(upstream_meta, dict) and upstream_meta:
        sections.append(
            "- **Upstream Metadata:** `"
            + _truncate(json.dumps(upstream_meta, ensure_ascii=False), 2000, "upstream_metadata")
            + "`"
        )

    sections.extend(
        [
            "",
            "## Rendered Inspect Sample Prompt (`agent='react'`)",
            "```text",
            _truncate(sample_input, max_prompt_chars, "sample_prompt"),
            "```",
        ]
    )

    # Data assets
    data_files = record.get("data_files") or []
    split_parts = record.get("split_parts") or []
    if data_files or split_parts:
        sections.append("")
        sections.append("## Provisioned Data Assets")
        sections.extend(_summarize_file_list([*data_files, *split_parts]))

    # Multistep details
    steps = record.get("steps") or []
    if bool(record.get("is_multistep")) and isinstance(steps, list):
        sections.append("")
        sections.append("## Multistep Configuration & Steps")
        ms_cfg = record.get("multistep_config")
        if ms_cfg:
            sections.append("```json")
            sections.append(json.dumps(ms_cfg, indent=2, ensure_ascii=False))
            sections.append("```")
        per_step_budget = max(2000, max_prompt_chars // max(1, len(steps)))
        for step in steps:
            if not isinstance(step, dict):
                continue
            s_idx = step.get("index")
            s_name = step.get("name", f"step_{s_idx}")
            s_instr = str(step.get("instruction") or "")
            s_files = step.get("data_files") or []
            sections.append(f"### Step {s_idx} (`{s_name}`)")
            if s_files:
                sections.append("Released data files:")
                sections.extend(_summarize_file_list(s_files))
            else:
                sections.append("Released data files: (none)")
            sections.append("```text")
            sections.append(_truncate(s_instr, per_step_budget, f"{s_name}_instruction"))
            sections.append("```")

    # Grader specification
    grader_payload = {
        "grader": record.get("grader"),
        "graders": record.get("graders"),
        "scoring": record.get("scoring"),
    }
    grader_json = json.dumps(grader_payload, indent=2, ensure_ascii=False)
    sections.extend(
        [
            "",
            "## Grader Specification",
            "```json",
            _truncate(grader_json, max_grader_chars, "grader_spec"),
            "```",
        ]
    )

    # Synthesized reference solution
    gold = build_gold_answer(
        grader=record.get("grader") if isinstance(record.get("grader"), dict) else None,
        graders=record.get("graders") if isinstance(record.get("graders"), list) else None,
    )
    if gold:
        gold_json = json.dumps(gold, indent=2, ensure_ascii=False)
        sections.extend(
            [
                "",
                "## Synthesized Reference Answer (`build_gold_answer`)",
                "```json",
                _truncate(gold_json, 4000, "gold_answer"),
                "```",
            ]
        )

    # Author notes (if present)
    notes = str(record.get("notes") or "").strip()
    if notes:
        sections.extend(
            [
                "",
                "## Author Notes",
                "```text",
                _truncate(notes, 4000, "author_notes"),
                "```",
            ]
        )

    # Deterministic lint summary
    if lint_result is not None:
        sections.append("")
        sections.append("## Deterministic Static Lint Findings")
        if not lint_result.findings:
            sections.append(
                "- All deterministic lint checks (LBB001-LBB008) PASSED with 0 findings."
            )
        else:
            for f in lint_result.findings:
                sections.append(
                    f"- [{f.severity.upper()}] `{f.rule_id}` ({f.rule_name}): {f.message}"
                )

    return "\n".join(sections)


def _summarize_compose_profile(compose_path: Path) -> str:
    """Summarize sandbox isolation properties for a single Docker Compose file."""
    rel = compose_path.relative_to(PACKAGE_DIR)
    text = compose_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text)
    services = parsed.get("services") if isinstance(parsed, dict) else None
    x_modal = parsed.get("x-modal") if isinstance(parsed, dict) else None
    if isinstance(services, dict) and services:
        svc_dicts = [svc for svc in services.values() if isinstance(svc, dict)]
        has_no_net = bool(svc_dicts) and all(svc.get("network_mode") == "none" for svc in svc_dicts)
        has_privileged = any(bool(svc.get("privileged")) for svc in svc_dicts)
        has_host_mounts = any(bool(svc.get("volumes")) for svc in svc_dicts)
    else:
        has_no_net = bool(
            re.search(r"^\s*network_mode\s*:\s*[\"']?none[\"']?\s*$", text, re.MULTILINE)
        )
        has_privileged = bool(
            re.search(r"^\s*privileged\s*:\s*(?:true|yes)\s*$", text, re.MULTILINE | re.IGNORECASE)
        )
        has_host_mounts = bool(re.search(r"^\s*volumes\s*:", text, re.MULTILINE))
    modal_block_net: bool | str = (
        bool(x_modal.get("block_network"))
        if isinstance(x_modal, dict) and "block_network" in x_modal
        else "inherited"
    )
    return (
        f"- `{rel}` (`network_mode: none`: `{has_no_net}`, "
        f"`x-modal.block_network`: `{modal_block_net}`, "
        f"`privileged`: `{has_privileged}`, `host_bind_mounts`: `{has_host_mounts}`)"
    )


def _summarize_manifest(manifest_path: Path) -> str | None:
    """Return a compact JSON summary of manifest provenance fields."""
    if not manifest_path.is_file():
        return None
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    summary = {
        "total_tasks": raw.get("total_tasks"),
        "hf_dataset": raw.get("hf_dataset"),
        "upstream_commits": raw.get("upstream_commits"),
    }
    return json.dumps(summary, indent=2, ensure_ascii=False)


def build_submission_dossier(
    repo_root: Path | None = None,
    *,
    lint_results: list[TaskLintResult] | None = None,
    max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
) -> str:
    """Build a package-level dossier for LLM pre-review against inspect_evals standards."""
    root = repo_root if repo_root is not None else PACKAGE_DIR.parent.parent
    files_to_include: list[tuple[str, Path]] = [
        ("src/latchbiobench/eval.yaml", PACKAGE_DIR / "eval.yaml"),
        ("pyproject.toml", root / "pyproject.toml"),
        ("NOTICE", root / "NOTICE"),
        ("README.md", root / "README.md"),
        ("src/latchbiobench/latchbiobench.py", PACKAGE_DIR / "latchbiobench.py"),
        ("src/latchbiobench/scorer.py", PACKAGE_DIR / "scorer.py"),
        ("src/latchbiobench/prompts.py", PACKAGE_DIR / "prompts.py"),
        ("src/latchbiobench/graders/__init__.py", PACKAGE_DIR / "graders" / "__init__.py"),
        ("src/latchbiobench/graders/rubric.py", PACKAGE_DIR / "graders" / "rubric.py"),
        ("src/latchbiobench/data_manifest.py", PACKAGE_DIR / "data_manifest.py"),
        ("src/latchbiobench/docker/tier1/compose.yaml", DOCKER_DIR / "tier1" / "compose.yaml"),
        (
            "src/latchbiobench/docker/harbor/cvdbench/compose.yaml",
            DOCKER_DIR / "harbor" / "cvdbench" / "compose.yaml",
        ),
    ]

    sections: list[str] = [
        "# Inspect Evals Submission Dossier: `latchbiobench`",
        "",
        "## Docker Compose Profiles Summary",
    ]
    compose_files = sorted(DOCKER_DIR.rglob("compose.yaml"))
    for cf in compose_files:
        sections.append(_summarize_compose_profile(cf))

    manifest_summary = _summarize_manifest(MANIFEST_PATH)
    if manifest_summary is not None:
        sections.extend(
            [
                "",
                "## Manifest Summary (`src/latchbiobench/data/manifest.json`)",
                "```json",
                manifest_summary,
                "```",
            ]
        )

    if lint_results is not None:
        total = len(lint_results)
        err_tasks = sum(1 for r in lint_results if r.error_count > 0)
        warn_tasks = sum(1 for r in lint_results if r.warning_count > 0)
        sections.extend(
            [
                "",
                "## Static Task Lint Summary",
                f"- Tasks checked: {total} | Tasks with errors: {err_tasks} | Tasks with warnings: {warn_tasks}",
            ]
        )

    for label, path in files_to_include:
        sections.append("")
        sections.append(f"## File: `{label}`")
        if not path.is_file():
            sections.append("*(file missing)*")
            continue
        content = path.read_text(encoding="utf-8")
        sections.append("```")
        sections.append(_truncate(content, max_file_chars, label))
        sections.append("```")

    return "\n".join(sections)
