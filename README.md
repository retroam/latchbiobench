# latchbiobench

Unified Inspect AI benchmark combining all publicly runnable LatchBio bioinformatics and biosecurity agent evaluations (excluding scBench).

<!-- Contributors: Automatically Generated -->
Contributed by [@retroam](https://github.com/retroam)
<!-- /Contributors: Automatically Generated -->

<!-- Usage: Automatically Generated -->
## Usage

First, install dependencies:

```bash
uv sync
```

Then run evaluations:

```bash
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano
```

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from latchbiobench import latchbiobench
eval(latchbiobench)
```

If your directory name doesn't match your package name but you have registered your eval task, you can also run:

```bash
uv run inspect eval latchbiobench --model openai/gpt-5-nano
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

If you don't want to specify `--model` each time, create a `.env` file:

```bash
INSPECT_EVAL_MODEL=anthropic/claude-opus-4-1-20250805
ANTHROPIC_API_KEY=<anthropic-api-key>
```
<!-- /Usage: Automatically Generated -->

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

- `agent` (`LatchBioAgent | None`): Agent harness (`"minisweagent"`, `"claudecode"`, `"openaicodex"`, or `"react"`). Defaults to `"minisweagent"` when `inspect-swe` is installed, else `"react"`. (default: `None`)
- `solver` (`Agent | Solver | None`): Custom solver override. When provided, `agent` is ignored. (default: `None`)
- `scorer` (`Scorer | None`): Custom scorer override (defaults to `latchbiobench_scorer()`). (default: `None`)
- `benchmarks` (`LatchBioBenchmark | str | Sequence[LatchBioBenchmark | str] | None`): Optional sub-benchmark filter (single name or list). (default: `None`)
- `tiers` (`LatchBioTier | str | Sequence[LatchBioTier | str] | None`): Optional tier filter (`tier1_json`, `tier2_deterministic`, `tier2_rubric`, `tier2_multistep`). (default: `None`)
- `include_rubric` (`bool`): Include LLM-rubric tasks (`dietbench`, `autoimmunitybench`, `peptide_discovery_txbench`, `cvdbench`). (default: `True`)
- `include_multistep` (`bool`): Include multistep sequential tasks (`peptide_discovery_txbench`, `cvdbench`). (default: `True`)
- `include_large_files` (`bool`): Include `stibacterialbench__eval-240730` (~4.9 GB rejoined FASTQs). (default: `True`)
- `rubric_model` (`Model | str | None`): Optional judge model for rubric tasks (defaults to Inspect's `grader` model role via `--model-role grader=...`). (default: `None`)
- `sandbox` (`SandboxEnvironmentType | None`): Optional task-level sandbox override. When `None`, each sample uses its benchmark-specific Docker Compose profile. (default: `None`)
- `shuffle` (`bool`): Whether to shuffle sample order. (default: `True`)
- `seed` (`int`): Random seed when `shuffle=True`. (default: `42`)
- `message_limit` (`int | None`): Optional maximum messages per step/sample. (default: `None`)
- `tool_timeout` (`int`): Timeout in seconds for bash tool calls (`react` solver). (default: `300`)
- `timeout` (`int`): Task-level time limit in seconds. (default: `1800`)
- `download_timeout` (`int`): Timeout in seconds for on-demand dataset provisioning. (default: `6000`)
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

Raw dataset binaries are never committed to this repo; `setup_sample_data` downloads only the files required by the selected samples directly into each sample's Docker sandbox. All upstream benchmark canary headers are stripped from sample prompts before evaluation.

## Scoring

`latchbiobench_scorer()` reads structured JSON answers exclusively from each task's expected answer file inside the sandbox (`eval_answer.json`, `analysis_output.json`, or `/var/lib/multistep/eval_answer.json` for multistep tasks) with no text-parsing fallback.

- **Deterministic tasks (52 tasks):** Graded with exact ports of `latch-eval-tools` 0.4.61 graders (`numeric_tolerance`, `numeric_range`, `label_set_jaccard`, `marker_gene_precision_recall`, `multiple_choice`, `spearman_rank_correlation`, `predicate_leaf`, `dict_match`, `all_of`, `average_of`, `any_of`).
- **Rubric and hybrid tasks (7 tasks):** Graded asynchronously via Inspect's model-grading interface (`--model-role grader=<provider/model>`, or `-T rubric_model=<provider/model>`), preserving each task's positive/negative `score_delta` weights, `steps_applied` scoping, and `passing_reward_threshold`.
- **Reported metrics:** `accuracy` and `stderr` (plus continuous `normalized_score` in sample score metadata).

Example commands:

```bash
# Deterministic subset only (52 tasks, no judge model required)
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano -T include_rubric=false

# Full 59-task benchmark with a dedicated rubric judge model
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano --model-role grader=anthropic/claude-sonnet-4-5

# Single sub-benchmark
uv run inspect eval latchbiobench/latchbiobench --model openai/gpt-5-nano -T benchmarks=spatialbench
```

## Deviations from the original implementation

| What changed | Why | Expected effect on scores |
| --- | --- | --- |
| Unified Tier 1 Dockerfile (`python:3.12-slim` + bioinformatics stack) instead of LatchBio's private platform worker image | Tier 1 JSON repos do not specify an ECR base image; Harbor Tier 2 tasks keep their exact upstream public ECR images | Minor differences possible if a task relies on an unlisted CLI tool |
| LLM rubric tasks (`dietbench`, `autoimmunitybench`, `peptide_discovery_txbench`, `cvdbench`) use Inspect's `--model-role grader` instead of hardcoded LatchBio proxy/Anthropic calls | Keeps judging provider-agnostic and integrated with Inspect transcripts/caching | Depends on the chosen grader model; bind the same judge model for closest parity |
| Multistep tasks (`cvdbench`, `peptide_discovery_txbench`) advance sequentially via `multistep_aware_solver` instead of the Harbor multi-step CLI runner | Runs inside standard Inspect `Task` execution while preserving `/usr/local/bin/submit_answer`, `/var/lib/multistep/eval_answer.json`, and step-gated data release | Equivalent step isolation and final grading contract |
| `variantbench` includes 6 of 8 public JSONs | The 2 non-benchmark neoantigen evals reference private `latch://` nodes absent from the public HF mirror | Matches the 6-task VariantBench slice in the upstream LatchBio Harbor adapter |

## Architecture

```text
load_latchbiobench_dataset (59 tasks, 13 benchmarks, per-sample Docker Compose)
        │
        ▼
setup_sample_data (on-demand HF / GitHub Release / pinned GitHub raw provisioning)
        │
        ▼
multistep_aware_solver
  ├── single-step: minisweagent / claudecode / openaicodex (inspect-swe) or react()
  └── multistep:   step-by-step data release + submit_answer ledger -> step solver
        │
        ▼
latchbiobench_scorer (reads eval_answer.json / analysis_output.json / multistep ledger)
  ├── deterministic graders (latch-eval-tools 0.4.61 parity)
  └── async Inspect rubric grader (--model-role grader=...)
```

## Getting started

```bash
uv sync
uv run pre-commit install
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
  latchbiobench.py        @task latchbiobench(), agent resolution, gold_solver
  dataset.py              enums, filtering, record_to_sample()
  data_manifest.py        HF + GitHub raw/release manifest helpers
  multistep.py            on-demand data provisioning & multistep solver loop
  scorer.py               file-based answer extraction & scoring
  prompts.py              system & submission prompts
  eval.yaml               eval metadata and version
  graders/                deterministic (latch-eval-tools 0.4.61) + Inspect rubric graders
  data/                   manifest.json + 59 canary-stripped task JSON specs
  docker/                 Tier 1 Dockerfile + 9 Harbor ECR compose configs
tests/
  test_latchbiobench.py   dataset, filtering, manifest, gold-answer parity, scorer
  test_graders.py         unit tests for all deterministic graders
  test_rubric_and_multistep.py  mocked LLM rubric & multistep solver tests
agent_artefacts/trajectory_analysis/inspect_scout/   Scout scanners for the transcript audit
```

## Skills

The `inspect-evals` skills (create-eval, investigate-dataset, ensure-test-coverage, read-eval-logs, check-trajectories-workflow, eval-validity-review, eval-report-workflow) come from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills).

- Claude Code: open this folder and trust it. The plugin loads from `.claude/settings.json`; skills appear as `/inspect-evals:<name>`.
- Codex: `codex plugin marketplace add Generality-Labs/agent-skills` then `codex plugin add inspect-evals@generality`, once per machine.
- Other agents: `npx skills add Generality-Labs/agent-skills --agent <agent>`.

## Keeping up with the template

Run `uvx copier update` to pull template changes.
`README.md`, `src/latchbiobench/` and `tests/latchbiobench/` are never overwritten by an update.
