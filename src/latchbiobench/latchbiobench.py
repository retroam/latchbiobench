"""Unified Inspect AI evaluation combining all publicly runnable LatchBio benchmarks (excluding scBench)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import import_module
from typing import Any, Literal, Protocol, cast

from inspect_ai import Task, task
from inspect_ai.agent import Agent, AgentPrompt, react
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import Model, model_roles
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import bash
from inspect_ai.util import SandboxEnvironmentType
from inspect_ai.util import sandbox as get_sandbox
from inspect_evals_utils.metadata import load_eval_version

from latchbiobench.data_manifest import get_sandbox_compose_path
from latchbiobench.dataset import (
    LatchBioBenchmark,
    LatchBioTier,
    load_latchbiobench_dataset,
    resolve_sandbox_spec,
)
from latchbiobench.multistep import (
    DEFAULT_DOWNLOAD_TIMEOUT,
    multistep_aware_solver,
    setup_sample_data,
)
from latchbiobench.prompts import (
    SUPPORTED_AGENTS,
    SYSTEM_PROMPT,
    LatchBioAgent,
    strip_upstream_completion_signal,
)
from latchbiobench.scorer import latchbiobench_scorer

EVAL_VERSION = load_eval_version(__file__)

DEFAULT_TOOL_TIMEOUT = 300
DEFAULT_TASK_TIMEOUT = 1800
SandboxProvider = Literal["docker", "modal"]
DEFAULT_SANDBOX: SandboxEnvironmentType = (
    "docker",
    str(get_sandbox_compose_path("tier1")),
)


class _InspectSweModule(Protocol):
    def mini_swe_agent(self, *, system_prompt: str) -> Agent: ...
    def claude_code(self) -> Agent: ...
    def codex_cli(self) -> Agent: ...


def _load_inspect_swe() -> _InspectSweModule:
    try:
        return cast(_InspectSweModule, import_module("inspect_swe"))
    except ModuleNotFoundError as exc:
        if exc.name != "inspect_swe":
            raise
        raise ImportError(
            "inspect-swe is required for named CLI agents (minisweagent, claudecode, openaicodex). "
            "Install it with: uv add inspect-swe"
        ) from None


def _fallback_solver(tool_timeout: int = DEFAULT_TOOL_TIMEOUT) -> Agent:
    """Inspect-native ReAct solver with bash tool and submit() termination."""
    return react(
        prompt=AgentPrompt(
            instructions=SYSTEM_PROMPT,
            assistant_prompt=None,
            handoff_prompt=None,
        ),
        tools=[bash(tool_timeout)],
        attempts=1,
    )


def _make_agent(
    agent: LatchBioAgent,
    tool_timeout: int = DEFAULT_TOOL_TIMEOUT,
) -> Agent | Solver:
    if agent == "react":
        return _fallback_solver(tool_timeout)
    inspect_swe = _load_inspect_swe()
    if agent == "minisweagent":
        if not hasattr(inspect_swe, "mini_swe_agent"):
            raise ImportError(
                "mini_swe_agent is not available in the installed inspect-swe version."
            )
        return inspect_swe.mini_swe_agent(system_prompt=SYSTEM_PROMPT)
    if agent == "claudecode":
        return inspect_swe.claude_code()
    if agent == "openaicodex":
        return inspect_swe.codex_cli()
    supported = ", ".join(SUPPORTED_AGENTS)
    raise ValueError(f"Unknown agent {agent!r}. Choose from: {supported}")


def _resolve_effective_agent(agent: LatchBioAgent) -> LatchBioAgent:
    if agent not in SUPPORTED_AGENTS:
        supported = ", ".join(SUPPORTED_AGENTS)
        raise ValueError(f"Unknown agent {agent!r}. Choose from: {supported}")
    return agent


def _resolve_solver(
    agent: LatchBioAgent,
    custom_solver: Agent | Solver | None,
    tool_timeout: int,
) -> tuple[Agent | Solver, LatchBioAgent | None]:
    if custom_solver is not None:
        return custom_solver, None
    effective_agent = _resolve_effective_agent(agent)
    return _make_agent(effective_agent, tool_timeout), effective_agent


def _preflight_rubric_judge(
    dataset: MemoryDataset,
    *,
    scorer: Scorer | None,
    rubric_model: Model | str | None,
) -> None:
    """Fail fast before running samples if selected rubric tasks lack a judge."""
    if scorer is not None:
        return
    if not any(bool(sample.metadata and sample.metadata.get("uses_rubric")) for sample in dataset):
        return
    if isinstance(rubric_model, Model):
        return
    if isinstance(rubric_model, str):
        if not rubric_model.strip():
            raise ValueError(
                "rubric_model must be a non-empty '<provider/model>' string or Model instance."
            )
        return
    if model_roles().get("grader") is not None:
        return
    raise ValueError(
        "Selected LatchBioBench samples include LLM-rubric tasks, which require a judge "
        "model. Pass `--model-role grader=<provider/model>` or "
        "`-T rubric_model=<provider/model>`, or run only deterministic tasks with "
        "`-T include_rubric=false`."
    )


@task
def latchbiobench(
    agent: LatchBioAgent = "react",
    solver: Agent | Solver | None = None,
    scorer: Scorer | None = None,
    benchmarks: LatchBioBenchmark | str | Sequence[LatchBioBenchmark | str] | None = None,
    tiers: LatchBioTier | str | Sequence[LatchBioTier | str] | None = None,
    include_rubric: bool = True,
    include_multistep: bool = True,
    include_large_files: bool = True,
    max_data_size_mb: float | None = None,
    rubric_model: Model | str | None = None,
    sandbox_provider: SandboxProvider = "docker",
    sandbox: SandboxEnvironmentType | None = None,
    shuffle: bool = True,
    seed: int = 42,
    message_limit: int | None = None,
    tool_timeout: int = DEFAULT_TOOL_TIMEOUT,
    timeout: int | None = DEFAULT_TASK_TIMEOUT,
    download_timeout: int = DEFAULT_DOWNLOAD_TIMEOUT,
) -> Task:
    """Run the unified LatchBioBench evaluation (59 tasks across 13 benchmarks, excluding scBench).

    Args:
        agent: Agent harness (``"react"``, ``"minisweagent"``,
            ``"claudecode"``, or ``"openaicodex"``). Defaults to Inspect's
            native ``"react"`` solver. Named CLI harnesses require
            ``inspect-swe``.
        solver: Custom solver override. When provided, ``agent`` is ignored.
        scorer: Custom scorer override. Uses ``latchbiobench_scorer()`` when
            ``None``.
        benchmarks: Optional sub-benchmark filter (name or list of names).
        tiers: Optional tier filter (``tier1_json``, ``tier2_deterministic``,
            ``tier2_rubric``, ``tier2_multistep``).
        include_rubric: Include LLM-rubric tasks (``dietbench``,
            ``autoimmunitybench``, ``peptide_discovery_txbench``, ``cvdbench``).
        include_multistep: Include multistep sequential tasks
            (``peptide_discovery_txbench``, ``cvdbench``).
        include_large_files: Include the split-file genomic task
            ``stibacterialbench__eval-240730`` (~4.9 GB reassembled FASTQs).
            Some single-file Tier 1 tasks exceed 9 GB regardless of this flag;
            use ``max_data_size_mb`` to cap total download size for smoke runs.
        max_data_size_mb: Optional maximum known or estimated task data download
            size in decimal megabytes. Tasks exceeding this cap are excluded for
            lightweight smoke runs.
        rubric_model: Optional judge model for rubric tasks. When ``None``,
            uses Inspect's ``grader`` model role via ``--model-role grader=...``.
        sandbox_provider: Sandbox backend for per-benchmark compose files
            (``"docker"`` or ``"modal"`` via ``inspect-sandboxes``).
        sandbox: Optional task-level sandbox override. When ``None``, each
            sample uses its benchmark-specific Docker Compose profile (upstream
            LatchBio public ECR images for Harbor benchmarks, and the unified
            Tier 1 Dockerfile for JSON benchmarks).
        shuffle: Whether to shuffle sample order.
        seed: Random seed when ``shuffle=True``.
        message_limit: Optional maximum messages per step/sample.
        tool_timeout: Timeout in seconds for bash tool calls (``react`` solver).
        timeout: Agent working-time limit in seconds, excluding data
            provisioning time.
        download_timeout: Separate timeout budget in seconds for on-demand
            dataset provisioning.
    """
    use_per_benchmark_sandbox = sandbox is None
    effective_agent: LatchBioAgent | None = (
        None if solver is not None else _resolve_effective_agent(agent)
    )

    dataset = load_latchbiobench_dataset(
        benchmarks=benchmarks,
        tiers=tiers,
        include_rubric=include_rubric,
        include_multistep=include_multistep,
        include_large_files=include_large_files,
        max_data_size_mb=max_data_size_mb,
        agent=effective_agent,
        use_per_benchmark_sandbox=use_per_benchmark_sandbox,
        sandbox_provider=sandbox_provider,
        shuffle=shuffle,
        seed=seed,
    )

    if effective_agent != "minisweagent":
        for sample in dataset:
            if isinstance(sample.input, str):
                sample.input = strip_upstream_completion_signal(sample.input)

    _preflight_rubric_judge(
        dataset,
        scorer=scorer,
        rubric_model=rubric_model,
    )

    step_solver: Agent | Solver = (
        solver
        if solver is not None
        else _make_agent(
            cast(LatchBioAgent, effective_agent),
            tool_timeout,
        )
    )

    outer_time_limit = timeout + download_timeout if timeout is not None else None
    default_sbx: SandboxEnvironmentType = (
        DEFAULT_SANDBOX
        if sandbox_provider == "docker"
        else resolve_sandbox_spec(
            get_sandbox_compose_path("tier1"),
            sandbox_provider=sandbox_provider,
        )
    )

    return Task(
        dataset=dataset,
        setup=setup_sample_data(download_timeout=download_timeout),
        solver=multistep_aware_solver(
            step_solver,
            download_timeout=download_timeout,
            agent=effective_agent,
        ),
        scorer=scorer or latchbiobench_scorer(rubric_model=rubric_model),
        sandbox=sandbox if sandbox is not None else default_sbx,
        message_limit=message_limit,
        working_limit=timeout,
        time_limit=outer_time_limit,
        version=EVAL_VERSION,
    )


def _set_nested(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _synthesize_predicate_value(pred: dict[str, Any]) -> Any:
    op = pred.get("op")
    if op == "equals":
        return pred["arg"]
    if op == "in":
        return pred["args"][0]
    if op == "unordered_set_eq":
        return list(pred["expected"])
    if op == "f1":
        return list(pred["expected"])
    if op in ("jaccard", "jaccard_ge"):
        return list(pred["possible_sets"][0])
    if op == "weighted_label":
        table = pred.get("table", {})
        if table:
            return max(table.items(), key=lambda kv: float(kv[1]))[0]
        return ""
    if op == "field":
        return {pred["name"]: _synthesize_predicate_value(pred["body"])}
    if op == "and":
        merged: dict[str, Any] = {}
        for sub in pred["args"]:
            val = _synthesize_predicate_value(sub)
            if isinstance(val, dict):
                merged.update(val)
            else:
                return val
        return merged
    if op == "or":
        return _synthesize_predicate_value(pred["args"][0])
    return True


def _populate_gold_from_spec(spec: dict[str, Any], out: dict[str, Any]) -> None:
    # Handle bare predicate leaf inside composites
    if "predicate" in spec and "type" not in spec:
        if spec.get("role") == "hard_fail":
            return
        val = _synthesize_predicate_value(spec["predicate"])
        af = spec.get("answer_field")
        if isinstance(af, str) and af:
            key = af.removeprefix("$.")
            _set_nested(out, key, val)
        elif isinstance(val, dict):
            out.update(val)
        return

    gtype = spec.get("type", "")
    config = spec.get("config", {})
    if not isinstance(config, dict):
        return

    if gtype in ("numeric_tolerance", "numeric_range"):
        for field, val in (config.get("ground_truth") or {}).items():
            _set_nested(out, str(field), val)
    elif gtype == "multiple_choice":
        ans_field = str(config.get("answer_field", "answer"))
        correct = config.get("correct_answers", [config.get("correct_answer", "")])
        out[ans_field] = correct[0] if isinstance(correct, list) else correct
    elif gtype in ("label_set_jaccard", "jaccard_label_set"):
        ans_field = str(config.get("answer_field", "cell_types_predicted"))
        labels = list(config.get("ground_truth_labels", []))
        expected_count = config.get("expected_count")
        if isinstance(expected_count, int) and expected_count > 0:
            labels = labels[:expected_count]
        out[ans_field] = labels
    elif gtype == "marker_gene_precision_recall":
        ans_field = str(config.get("answer_field", "top_marker_genes"))
        canonical = config.get("canonical_markers", config.get("ground_truth_labels", []))
        expected_count = config.get("expected_count")
        if isinstance(canonical, list) and isinstance(expected_count, int):
            out[ans_field] = canonical[:expected_count]
        else:
            out[ans_field] = canonical
    elif gtype in ("spearman_rank_correlation", "ranking"):
        ans_field = str(config.get("answer_field", "predictions"))
        preds = dict(config.get("ground_truth", {}))
        required_total = config.get("required_total_count")
        if isinstance(required_total, int) and required_total > len(preds):
            idx = 1
            while len(preds) < required_total:
                cand = f"C{idx:04d}"
                if cand not in preds:
                    preds[cand] = 0.0
                idx += 1
        out[ans_field] = preds
    elif gtype == "predicate_leaf":
        if config.get("role") == "hard_fail":
            return
        val = _synthesize_predicate_value(config["predicate"])
        af = config.get("answer_field")
        if isinstance(af, str) and af:
            key = af.removeprefix("$.")
            _set_nested(out, key, val)
        elif isinstance(val, dict):
            out.update(val)
    elif gtype == "dict_match":
        ans_field = str(config["answer_field"])
        nested: dict[str, Any] = {}
        for k, entry in (config.get("ground_truth") or {}).items():
            if isinstance(entry, dict) and "predicate" in entry:
                if entry.get("role") != "hard_fail":
                    nested[k] = _synthesize_predicate_value(entry["predicate"])
            elif isinstance(entry, dict) and isinstance(entry.get("fields"), dict):
                sub_obj: dict[str, Any] = {}
                for fn, leaf in entry["fields"].items():
                    if isinstance(leaf, dict) and leaf.get("role") != "hard_fail":
                        sub_obj[fn] = _synthesize_predicate_value(leaf["predicate"])
                nested[k] = sub_obj
        out[ans_field] = nested
    elif gtype in ("all_of", "composite", "average_of"):
        for child in config.get("children", []):
            if isinstance(child, dict):
                _populate_gold_from_spec(child, out)
    elif gtype == "any_of":
        children = config.get("children", [])
        if children and isinstance(children[0], dict):
            _populate_gold_from_spec(children[0], out)
    elif gtype == "rubric":
        af = config.get("answer_field")
        criteria = config.get("criteria", [])
        positive = [
            str(c.get("description", ""))
            for c in criteria
            if isinstance(c, dict) and float(c.get("score_delta", 1.0)) > 0
        ]
        summary = "\n".join(f"- {d}" for d in positive)
        steps_set = {
            s for c in criteria if isinstance(c, dict) for s in (c.get("steps_applied") or [])
        }
        if steps_set and isinstance(af, str):
            for s in sorted(steps_set):
                step_criteria = [
                    str(c.get("description", ""))
                    for c in criteria
                    if isinstance(c, dict)
                    and float(c.get("score_delta", 1.0)) > 0
                    and s in (c.get("steps_applied") or [])
                ]
                _set_nested(out, f"step_{s}.{af}", "\n".join(f"- {d}" for d in step_criteria))
        elif isinstance(af, str):
            out[af] = summary


def build_gold_answer(
    *,
    grader: dict[str, Any] | None = None,
    graders: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Synthesize a passing reference answer dict from a task's grader spec(s)."""
    out: dict[str, Any] = {}
    if grader is not None:
        _populate_gold_from_spec(grader, out)
    if graders:
        for spec in graders:
            _populate_gold_from_spec(spec, out)
    return out


@solver(name="latchbiobench_gold_solver")
def gold_solver() -> Solver:
    """Oracle solver that writes the reference ground-truth JSON into the sandbox."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        answer_file = str(state.metadata.get("answer_file", "eval_answer.json"))
        gold = build_gold_answer(
            grader=state.metadata.get("grader"),
            graders=state.metadata.get("graders"),
        )
        await get_sandbox().write_file(answer_file, json.dumps(gold, indent=2))
        return state

    return solve  # type: ignore[return-value]


__all__ = [
    "DEFAULT_SANDBOX",
    "DEFAULT_TASK_TIMEOUT",
    "DEFAULT_TOOL_TIMEOUT",
    "EVAL_VERSION",
    "SUPPORTED_AGENTS",
    "LatchBioAgent",
    "LatchBioBenchmark",
    "LatchBioTier",
    "build_gold_answer",
    "gold_solver",
    "latchbiobench",
]
