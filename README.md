# latchbiobench

Unified Inspect AI benchmark combining all publicly runnable LatchBio bioinformatics and biosecurity agent evaluations (excluding scBench).

<!-- Contributors: Automatically Generated -->
Contributed by [@retroam](https://github.com/retroam)
<!-- /Contributors: Automatically Generated -->

## Usage

First, install dependencies:

```bash
uv sync
```

For a deterministic quick start (52 tasks, no judge model required):

```bash
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano -T include_rubric=false
```

For a lightweight smoke run that also excludes multi-GB downloads (some Tier 1 HuggingFace files exceed 9 GB even when `include_large_files=false`):

```bash
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano -T include_rubric=false -T max_data_size_mb=500 --limit 5
```

To run the full 59-task benchmark (including the 7 LLM-rubric tasks), configure an explicit judge via `--model-role grader=...` (or `-T rubric_model=...`). Running with rubric tasks enabled and no judge configured fails fast during task preflight before running any samples:

```bash
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano --model-role grader=anthropic/claude-sonnet-4-5
```

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from latchbiobench import latchbiobench

eval(latchbiobench(include_rubric=False), model="openai/gpt-5-nano")
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

If you don't want to specify `--model` each time, create a `.env` file:

```bash
INSPECT_EVAL_MODEL=anthropic/claude-sonnet-4-5
ANTHROPIC_API_KEY=<anthropic-api-key>
```

<!-- Options: Automatically Generated -->
## Options

You can control a variety of options from the command line. For example:

```bash
uv run inspect eval latchbiobench/latchbiobench --limit 10
uv run inspect eval latchbiobench/latchbiobench --max-connections 10
uv run inspect eval latchbiobench/latchbiobench --temperature 0.5
```

See `uv run inspect eval --help` for all available options.
<!-- /Options: Automatically Generated -->

<!-- Parameters: Automatically Generated -->
## Parameters

### `latchbiobench`

- `agent` (LatchBioAgent): Agent harness (``"react"``, ``"minisweagent"``, ``"claudecode"``, or ``"openaicodex"``). Defaults to Inspect's native ``"react"`` solver. Named CLI harnesses require ``inspect-swe``. (default: `'react'`)
- `solver` (Agent | Solver | None): Custom solver override. When provided, ``agent`` is ignored. (default: `None`)
- `scorer` (Scorer | None): Custom scorer override. Uses ``latchbiobench_scorer()`` when ``None``. (default: `None`)
- `benchmarks` (LatchBioBenchmark | str | Sequence[LatchBioBenchmark | str] | None): Optional sub-benchmark filter (name or list of names). (default: `None`)
- `tiers` (LatchBioTier | str | Sequence[LatchBioTier | str] | None): Optional tier filter (``tier1_json``, ``tier2_deterministic``, ``tier2_rubric``, ``tier2_multistep``). (default: `None`)
- `include_rubric` (bool): Include LLM-rubric tasks (``dietbench``, ``autoimmunitybench``, ``peptide_discovery_txbench``, ``cvdbench``). (default: `True`)
- `include_multistep` (bool): Include multistep sequential tasks (``peptide_discovery_txbench``, ``cvdbench``). (default: `True`)
- `include_large_files` (bool): Include the split-file genomic task ``stibacterialbench__eval-240730`` (~4.9 GB reassembled FASTQs). Some single-file Tier 1 tasks exceed 9 GB regardless of this flag; use ``max_data_size_mb`` to cap total download size for smoke runs. (default: `True`)
- `max_data_size_mb` (float | None): Optional maximum known or estimated task data download size in decimal megabytes. Tasks exceeding this cap are excluded for lightweight smoke runs. (default: `None`)
- `rubric_model` (Model | str | None): Optional judge model for rubric tasks. When ``None``, uses Inspect's ``grader`` model role via ``--model-role grader=...``. (default: `None`)
- `sandbox_provider` (SandboxProvider): Sandbox backend for per-benchmark compose files (``"docker"`` or ``"modal"`` via ``inspect-sandboxes``). (default: `'docker'`)
- `sandbox` (SandboxEnvironmentType | None): Optional task-level sandbox override. When ``None``, each sample uses its benchmark-specific Docker Compose profile (upstream LatchBio public ECR images for Harbor benchmarks, and the unified Tier 1 Dockerfile for JSON benchmarks). (default: `None`)
- `shuffle` (bool): Whether to shuffle sample order. (default: `True`)
- `seed` (int): Random seed when ``shuffle=True``. (default: `42`)
- `message_limit` (int | None): Optional maximum messages per step/sample. (default: `None`)
- `tool_timeout` (int): Timeout in seconds for bash tool calls (``react`` solver). (default: `300`)
- `timeout` (int | None): Agent working-time limit in seconds, excluding data provisioning time. (default: `1800`)
- `download_timeout` (int): Separate timeout budget in seconds for on-demand dataset provisioning. (default: `6000`)
<!-- /Parameters: Automatically Generated -->

## Dataset

LatchBioBench aggregates all **59 publicly runnable tasks across 13 LatchBio benchmark repositories** on [`github.com/latchbio`](https://github.com/latchbio), deliberately excluding `scBench` (which is already ported in `UKGovernmentBEIS/inspect_evals`). Prompt-only repos whose graders/data are withheld upstream are omitted.

| Tier | Benchmark | Tasks | Grading | Sandbox / Data Source |
| --- | --- | ---: | --- | --- |
| `tier1_json` | `spatialbench` | 16 | Deterministic (`numeric_tolerance`) | Tier 1 Dockerfile + HF `yxjia/latchbio-benchmarks-data` |
| `tier1_json` | `txbench_pp` | 12 | Deterministic (`all_of`, `numeric_tolerance`) | Tier 1 Dockerfile + HF `yxjia/latchbio-benchmarks-data` |
| `tier1_json` | `variantbench` | 6 | Deterministic (`all_of`, `label_set_jaccard`, `marker_gene_precision_recall`, `multiple_choice`, `numeric_tolerance`) | Tier 1 Dockerfile + HF `yxjia/latchbio-benchmarks-data` |
| `tier1_json` | `metagenomicsbench` | 4 | Deterministic (`all_of`, `numeric_tolerance`) | Tier 1 Dockerfile + HF `yxjia/latchbio-benchmarks-data` |
| `tier2_deterministic` | `biosecbench_optimization_protein` | 3 | Deterministic (`marker_gene_precision_recall`) | Upstream ECR image + pinned GitHub raw |
| `tier2_deterministic` | `viralstibench` | 3 | Deterministic (`all_of`, `numeric_range`) | Upstream ECR image + pinned GitHub raw |
| `tier2_deterministic` | `proteomicsbench_bottom_up` | 3 | Deterministic (`all_of`, `average_of`, `label_set_jaccard`, `numeric_range`, `numeric_tolerance`) | Upstream ECR image + pinned GitHub raw |
| `tier2_deterministic` | `stibacterialbench` | 3 | Deterministic (`average_of`, `numeric_range`, `numeric_tolerance`) | Upstream ECR image + pinned GitHub raw (incl. split-part assembly) |
| `tier2_deterministic` | `oligodesignbench` | 1 | Deterministic (`spearman_rank_correlation`) | Upstream ECR image + pinned GitHub raw |
| `tier2_deterministic` | `autoimmunitybench` (`eval-246761`) | 1 | Deterministic (`dict_match`, `predicate_leaf`, `numeric_tolerance`) | Upstream ECR image + GitHub Release (`data-v1`, SHA-256) |
| `tier2_rubric` | `dietbench` | 1 | Hybrid (`average_of`: `predicate_leaf` + LLM `rubric`) | Upstream ECR image + pinned GitHub raw |
| `tier2_rubric` | `autoimmunitybench` (`eval-257874`, `eval-257905`) | 2 | LLM `rubric` (+ `numeric_tolerance`) | Upstream ECR image + GitHub Release (`data-v1`, SHA-256) |
| `tier2_multistep` | `peptide_discovery_txbench` | 1 | Multistep (5 steps) + LLM `rubric` | Upstream ECR image + `submit_answer` + per-step data |
| `tier2_multistep` | `cvdbench` | 3 | Multistep (3–6 steps) + `average_of` + LLM `rubric` | Upstream ECR image + `submit_answer` + per-step data |

Raw dataset binaries are never committed to this repo. `setup_sample_data` (and per-step release in `multistep_aware_solver`) downloads and SHA-256 verifies only the files required by the selected samples on the trusted host and streams them into network-isolated (`network_mode: none`) Docker sandboxes. Provisioning time is excluded from the agent's working-time limit (`timeout`) and budgeted separately under `download_timeout`. For lightweight smoke runs, pass `-T max_data_size_mb=500` (or `1000`); `include_large_files=false` excludes only the split-file task `stibacterialbench__eval-240730` (~4.9 GB), whereas some Tier 1 HuggingFace files exceed 9 GB. All upstream benchmark canary headers are stripped from sample prompts before evaluation.

## Scoring

`latchbiobench_scorer()` reads structured JSON answers from each single-step task's expected answer file inside the sandbox (`eval_answer.json` or `analysis_output.json`) with no text-parsing fallback. For multistep tasks, the evaluator validates and freezes each step's accepted `submit_answer` record in evaluator-controlled `state.store` before releasing the next step's data, and grades exclusively from those frozen snapshots (missing or invalid submissions terminate the sample without releasing subsequent data).

- **Deterministic tasks (52 tasks):** Graded with deterministic ports adapted from `latch-eval-tools` (Apache-2.0, targeting 0.4.61 behavior: `numeric_tolerance`, `numeric_range`, `label_set_jaccard`, `marker_gene_precision_recall`, `multiple_choice`, `spearman_rank_correlation`, `predicate_leaf`, `dict_match`, `all_of`, `average_of`, `any_of`). Independent specification-based parity tests (`tests/test_grader_parity.py`) cover boundary values, partial credit, malformed answers, config errors, and hard-fail vetoes offline; runtime equivalence against an installed `latch-eval-tools==0.4.61` package is not cross-checked in CI.
- **Rubric and hybrid tasks (7 tasks):** Graded asynchronously via Inspect's model-grading interface (`--model-role grader=<provider/model>`, or `-T rubric_model=<provider/model>`), preserving each task's positive/negative `score_delta` weights, `steps_applied` scoping, and `passing_reward_threshold`. Malformed judge verdicts are retried up to `DEFAULT_VERDICT_RETRIES=2` times, and persistent unparseable responses raise `RubricGradingError` rather than being treated as negative verdicts.
- **Reported metrics:** `accuracy` and `stderr` (plus continuous `normalized_score` in sample score metadata).

Example commands:

```bash
# Deterministic subset only (52 tasks, no judge model required)
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano -T include_rubric=false

# Lightweight deterministic smoke run capping per-task downloads to 500 MB
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano -T include_rubric=false -T max_data_size_mb=500

# Full 59-task benchmark with a dedicated rubric judge model
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano --model-role grader=anthropic/claude-sonnet-4-5

# Single sub-benchmark
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano -T benchmarks=spatialbench
```

## Deviations from the original implementation

| What changed | Why | Expected effect on scores |
| --- | --- | --- |
| Unified Tier 1 Dockerfile (`python:3.12-slim` + pinned bioinformatics stack) instead of LatchBio's private platform worker image | Tier 1 JSON repos do not specify an ECR base image; Harbor Tier 2 tasks keep their exact upstream public ECR images | Minor differences possible if a task relies on an unlisted CLI tool |
| All 10 Docker Compose profiles unconditionally enforce `network_mode: none` for local Docker execution and `x-modal.block_network: true` for Modal execution (`sandbox_provider="modal"`), with trusted host-side data provisioning | Prevents agents from consulting external sources or future-step data across both Docker and Modal runs (`latchbiobench lint` `LBB004` verifies network isolation across all compose profiles) | Eliminates score inflation from outbound network access on both Docker and Modal |
| LLM rubric tasks (`dietbench`, `autoimmunitybench`, `peptide_discovery_txbench`, `cvdbench`) use Inspect's `--model-role grader` instead of hardcoded LatchBio proxy/Anthropic calls | Keeps judging provider-agnostic and integrated with Inspect transcripts/caching; retries malformed verdicts, anchors verdict parsing to the final line, wraps untrusted answers in escaped anti-injection delimiters, protects penalty criteria from truncation padding, and surfaces persistent failures as `RubricGradingError` | Depends on the chosen grader model; bind the same judge model for closest parity; hardens rubric scoring against prompt-injection and padding exploits |
| Multistep tasks (`cvdbench`, `peptide_discovery_txbench`) advance sequentially via `multistep_aware_solver` instead of the Harbor multi-step CLI runner | Runs inside standard Inspect `Task` execution with harness-tailored completion prompts (`react`, `minisweagent`, `claudecode`, `openaicodex`), exposes only steps `0..k` in `/etc/multistep/config.json` on each step, and freezes each accepted submission in evaluator-controlled `state.store` before releasing the next step's data | Equivalent step isolation and tamper-resistant grading contract without Step-0 future-schema leakage |
| `oligodesignbench__eval-260879` offline sandbox prompt alignment | Upstream prompt referenced external data/web lookup; aligned prompt wording to explicitly reflect the network-isolated (`network_mode: none`) sandbox and local `candidates.csv` clean-room workflow | Prevents wasted agent turns on blocked outbound requests; keeps offline scoring fair and reproducible |
| Prompt and schema clarifications across Tier 1 and Tier 2 tasks (`cvdbench`, `variantbench`, `spatialbench`, `peptide_discovery_txbench`) | Stripped upstream `<EVAL_ANSWER>` XML wrapper tags from Tier 1 prompts, clarified single-invocation `submit_answer` usage for multistep tasks, and resolved minor prompt/schema ambiguities caught during pre-human LLM review | Eliminates formatting/submission pitfalls unrelated to scientific reasoning; minor upward effect possible on tasks previously penalized by ambiguous submission instructions |
| Non-negative bounds (`min_value: 0`) and strict grader type/hard-fail enforcement across deterministic tasks | Blocks invalid negative counts/percentages (`spatialbench`, `variantbench`, `stibacterialbench`, `cvdbench`), boolean-to-int coercion, case-sensitive `hard_fail` bypasses, and latent per-celltype precision / additive-leaf bugs while preserving upstream scientific ground truth | Eliminates degenerate invalid-answer passes without changing valid scientific acceptance windows |
| Known upstream tolerance and rubric calibration caveats preserved for upstream fidelity | Several upstream tasks retain wide numeric tolerance windows (e.g., `spatialbench` `DR01`/`NORM01`/`SPATIAL07`/`SPATIAL10`/`curio_ovary_*`, `variantbench` `cis_mr_bcaa`/`chry_father_son_concordance_11`, `cvdbench` echo/staging windows), multi-synonym or ungraded prompt fields (`txbench_pp`), or positive-only LLM rubrics (`cvdbench`, `peptide_discovery_txbench`) that are kept intact to stay faithful to pinned upstream benchmarks | Keeps scores comparable to upstream LatchBio baselines; pair headline scores with Scout trajectory audits to flag zero-work or wide-tolerance edge cases |
| `variantbench` includes 6 of 8 public JSONs | The 2 non-benchmark neoantigen evals reference private `latch://` nodes absent from the public HF mirror | Matches the 6-task VariantBench slice in the upstream LatchBio Harbor adapter |

## Architecture

```text
load_latchbiobench_dataset (59 tasks, 13 benchmarks, per-sample network-isolated Docker Compose)
        │
        ▼
setup_sample_data (trusted host-side HF / GitHub Release / pinned GitHub raw download + SHA-256;
                   streamed into network_mode: none sandboxes under separate download_timeout)
        │
        ▼
multistep_aware_solver (agent working_limit=timeout; harness-tailored prompts)
  ├── single-step: react() (default) or minisweagent / claudecode / openaicodex (inspect-swe)
  └── multistep:   step-gated host provisioning + submit_answer -> frozen state.store snapshot
        │
        ▼
latchbiobench_scorer (single-step answer files or frozen multistep state.store snapshots)
  ├── deterministic graders (adapted from latch-eval-tools 0.4.61)
  └── async Inspect rubric grader (--model-role grader=..., retries + RubricGradingError)
```

## Getting started

```bash
uv sync
uv run pre-commit install

# Deterministic quick start (no judge required)
uv run inspect eval latchbiobench/latchbiobench --model anthropic/claude-sonnet-4-5 -T include_rubric=false

# Full benchmark (with explicit rubric grader)
uv run inspect eval latchbiobench/latchbiobench --model anthropic/claude-sonnet-4-5 --model-role grader=anthropic/claude-sonnet-4-5

uv run inspect view
```

Put `INSPECT_EVAL_MODEL` and your API keys in a `.env` file (it is git-ignored) to avoid passing `--model` each time.

## Checks and tests

```bash
make check   # ruff, basedpyright, inspect-evals-lint, generated README sections, pre-commit
make test    # pytest
```

Slow tests run with `uv run pytest --runslow`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the other gates and markers.

## Layout

```text
src/latchbiobench/
  latchbiobench.py        @task latchbiobench(), judge preflight, agent resolution, gold_solver
  dataset.py              enums, filtering (incl. max_data_size_mb), record_to_sample()
  data_manifest.py        HF + GitHub raw/release manifest helpers
  multistep.py            trusted host-side data provisioning & multistep solver loop
  scorer.py               file-based & multistep-store answer extraction & scoring
  prompts.py              harness-tailored system & submission prompts
  eval.yaml               eval metadata and version
  graders/                deterministic (adapted from latch-eval-tools 0.4.61) + Inspect rubric graders
  data/                   manifest.json + 59 canary-stripped task JSON specs
  docker/                 network-isolated Tier 1 Dockerfile + 9 Harbor ECR compose configs
tests/
  test_latchbiobench.py        dataset, filtering, manifest, gold-answer parity, scorer
  test_graders.py              unit tests for all deterministic graders
  test_grader_parity.py        independent specification-based grader parity & edge-case tests
  test_rubric_verdict.py       malformed rubric verdict retry & error-surfacing tests
  test_rubric_and_multistep.py mocked LLM rubric & multistep tamper/missing-submission tests
  test_provisioning.py         separate download timeout budget, host provisioning & size filter tests
  test_docker_network.py       Compose network isolation & Docker egress-blocking tests
  test_prompts_and_preflight.py harness-tailored prompts & rubric judge preflight tests
agent_artefacts/trajectory_analysis/inspect_scout/   Scout scanners for the transcript audit
```

## Changelog

### [2-C]

- Hardened scorer and LLM-rubric grading: propagated missing grader metadata and invalid grader configuration (`ValueError`) instead of silently scoring `INCORRECT`, handled agent-caused answer-file `OSError`s (`ENOENT`/`EISDIR`/`EACCES`/`ENOTDIR`) cleanly as missing answers, anchored rubric verdict parsing to the final non-empty line, wrapped untrusted agent answers in escaped anti-injection delimiters, and protected negative-delta penalty criteria from `truncation_length` prefix-padding.
- Fixed deterministic grader bugs: rejected `bool` coercion in numeric, predicate, and multiple-choice graders; normalized string case and non-list inputs for `hard_fail` predicates; enforced precision in per-celltype marker-gene grading; and fixed `any_of` / `average_of` handling of zero-score `role="additive"` leaves.
- Enforced non-negative lower bounds (`min_value: 0`) on non-negative count and percentage fields across `spatialbench`, `variantbench`, `stibacterialbench`, and `cvdbench` without changing upstream scientific ground truth.
- Hardened multistep and sandbox execution: wrote `/etc/multistep/config.json` per step to eliminate Step-0 future-schema leaks, enforced unconditional `x-modal.block_network: true` on Modal with no external volume mounts, made `agent="react"` the explicit default harness, pinned Tier 1 Dockerfile packages, and upgraded `latchbiobench lint` (`LBB004` Modal network posture check and `LBB009` adversarial sanity checks).
- Ported pre-human review improvements: stripped upstream `<EVAL_ANSWER>` XML wrapper tags from Tier 1 prompts, clarified single-invocation `submit_answer` instructions on multistep tasks, aligned `oligodesignbench__eval-260879` prompt wording with offline execution, refined `cvdbench`/`variantbench`/`spatialbench`/`peptide_discovery_txbench` prompts and `inspect_eval_task_review.toml`, added the `latchbiobench check` / `latchbiobench lint` CLI, and moved `docent` to dev dependencies.

### [2-B]

- Added Modal sandbox provider support (`sandbox_provider="modal"` via `inspect-sandboxes`).
- Enforced additional deterministic grader constraints (`min_value`/`integer` on `DR01`, `expected_count` uniqueness on `PRISM_V10`, `disjoint_fields` on `DMA_02`, `required_total_count` on `oligodesignbench__eval-260879`) and preserved nested rubric criterion verdicts inside composite graders.
- Wired Epoch AI Rubric v1.1 Inspect Scout flaw scanners and upgraded trajectory audit triage scripts.

### [2-A]

- Enforced per-step submission validation and evaluator-controlled `state.store` snapshots in multistep solving before releasing subsequent step data; missing or invalid submissions terminate cleanly without releasing new data.
- Isolated all 10 Docker Compose profiles with `network_mode: none` and moved dataset provisioning to trusted host-side downloads with SHA-256 verification and streaming copy into containers.
- Retried malformed LLM-rubric judge verdicts up to `DEFAULT_VERDICT_RETRIES=2` times and surfaced persistent failures as `RubricGradingError` instead of treating them as negative verdicts.
- Separated provisioning/download time (`download_timeout`, suspended from `working_limit`) from the agent time budget (`timeout`), and added `max_data_size_mb` for lightweight smoke runs.
- Added fail-fast preflight validation when rubric tasks are selected without a configured judge, tailored completion prompts per agent harness, fixed deterministic grader parity edge cases, and targeted root `README.md` in `make readmes` / CI checks.

## Skills

The `inspect-evals` skills (create-eval, investigate-dataset, ensure-test-coverage, read-eval-logs, check-trajectories-workflow, eval-validity-review, eval-report-workflow) come from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills).

- Claude Code: open this folder and trust it. The plugin loads from `.claude/settings.json`; skills appear as `/inspect-evals:<name>`.
- Codex: `codex plugin marketplace add Generality-Labs/agent-skills` then `codex plugin add inspect-evals@generality`, once per machine.
- Other agents: `npx skills add Generality-Labs/agent-skills --agent <agent>`.

## Keeping up with the template

Run `uvx copier update` to pull template changes.
`README.md`, `src/latchbiobench/` and `tests/latchbiobench/` are never overwritten by an update.
