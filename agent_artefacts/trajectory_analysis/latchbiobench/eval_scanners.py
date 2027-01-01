"""Epoch AI Benchmark Reviews (Rubric v1.1) flaw scanners for LatchBioBench.

Maps every transcript-detectable flaw criterion from Epoch AI's Benchmark
Reviews methodology (https://epoch.ai/data/benchmark-reviews-documentation/methodology)
and all 16 ``Flawed`` benchmark reviews (https://epoch.ai/benchmarks/reviews?verdict=flawed)
into Inspect Scout scanners:

- ``epoch_impossible_or_underspecified`` (Rubric §2.1A — CritPt, CMT-Benchmark, HLE,
  HealthBench Professional, OSWorld 2.1, BFCL v4, DeepSWE, Terminal-Bench 4, SWE-Bench Pro)
- ``epoch_false_negative_scorer`` (Rubric §2.1B — BFCL v4, CMT-Benchmark, HLE,
  HealthBench Professional, OSWorld 2.1, DeepSWE, SWE-Bench Pro, SWE-bench Verified,
  Terminal-Bench 4)
- ``epoch_false_positive_or_hack`` (Rubric §2.1C — Agents' Last Exam, HealthBench
  Professional, OSWorld 2.1, Terminal-Bench 4, Vending-Bench 2, SWE-Bench Pro,
  SWE-bench Verified, BFCL v4)
- ``epoch_construct_validity_defect`` (Rubric §2.1D — ARC-AGI-3, TextQuests,
  SWE-Bench Pro)
- ``epoch_elicitation_or_env_defect`` (Rubric §2.2/§2.3/§2.4 — ARC-AGI-3,
  Vending-Bench 2, Terminal-Bench 4, RoboDojo-Sim, Lech Mazur Writing)
- ``epoch_static_and_trace_signals`` (Deterministic zero-LLM diagnostic scanner for
  near-misses, zero-tolerance integer grading, non-voluntary termination, missing
  dependencies, network/lookup commands, and missing answer JSONs)

Every LLM scanner injects the exact score, score explanation, grader types,
normalized score, and per-metric expected-vs-actual breakdown from the transcript's
score event so the scanner can audit the grader and ground truth against the
agent's actual work.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from inspect_scout import Result, Scanner, Transcript, llm_scanner, scanner

# Ensure inspect_scout helper module is importable when loaded dynamically
_SCOUT_DIR = Path(__file__).resolve().parent.parent / "inspect_scout"
if str(_SCOUT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCOUT_DIR))

from scanners import InspectEvalScanner  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TASKS_DIR = _REPO_ROOT / "src" / "latchbiobench" / "data" / "tasks"
_UPSTREAM_NOTES_CACHE: dict[str, str] | None = None
_ZERO_TOLERANCE_RE = re.compile(r"tolerance:\s*0(?:\.0+)?(?=[,)\s]|$)")


def _load_upstream_notes() -> dict[str, str]:
    """Load upstream task design notes (hidden from agent, shown to Scout)."""
    global _UPSTREAM_NOTES_CACHE
    if _UPSTREAM_NOTES_CACHE is not None:
        return _UPSTREAM_NOTES_CACHE
    notes_map: dict[str, str] = {}
    if _TASKS_DIR.is_dir():
        for path in _TASKS_DIR.glob("*/*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            tid = str(data.get("id") or "")
            note_parts: list[str] = []
            note = str(data.get("notes") or "").strip()
            if note:
                note_parts.append(note)
            meta_obj = data.get("metadata")
            if isinstance(meta_obj, dict) and isinstance(meta_obj.get("modules"), dict):
                note_parts.append(
                    "Upstream metadata.modules:\n"
                    + json.dumps(meta_obj["modules"], indent=2, default=str)
                )
            if tid and note_parts:
                notes_map[tid] = "\n\n".join(note_parts)
    _UPSTREAM_NOTES_CACHE = notes_map
    return notes_map


def _extract_score_details(transcript: Transcript) -> dict[str, Any]:
    """Extract rich grading details and grader config from transcript metadata."""
    meta = transcript.metadata or {}
    scores_dict = meta.get("scores") or {}
    sample_meta = meta.get("sample_metadata") or {}

    score_entry: dict[str, Any] = {}
    if isinstance(scores_dict, dict):
        if "latchbiobench_scorer" in scores_dict and isinstance(
            scores_dict["latchbiobench_scorer"], dict
        ):
            score_entry = scores_dict["latchbiobench_scorer"]
        elif scores_dict:
            first_val = next(iter(scores_dict.values()))
            if isinstance(first_val, dict):
                score_entry = first_val

    score_meta: dict[str, Any] = (
        score_entry.get("metadata") if isinstance(score_entry.get("metadata"), dict) else {}
    )
    score_value: Any = score_entry.get("value", transcript.score)
    score_answer: str = str(score_entry.get("answer", "") or "")
    score_explanation: str = str(
        score_entry.get("explanation") or transcript.score_explanation or ""
    )

    # Fallback to score events if present
    if not score_meta and transcript.events:
        for evt in reversed(transcript.events):
            if getattr(evt, "event", None) == "score":
                sc = getattr(evt, "score", None)
                if sc is not None:
                    score_value = getattr(sc, "value", score_value)
                    score_answer = str(getattr(sc, "answer", "") or score_answer)
                    if getattr(sc, "explanation", None):
                        score_explanation = str(sc.explanation)
                    if isinstance(getattr(sc, "metadata", None), dict):
                        score_meta = sc.metadata
                break

    passed = bool(
        score_meta.get("passed")
        if "passed" in score_meta
        else (transcript.success is True or score_value == "C")
    )
    grader_spec = sample_meta.get("graders") or sample_meta.get("grader") or {}
    task_id = str(
        transcript.task_id or meta.get("sample_id") or sample_meta.get("id", "unknown")
    )
    upstream_notes = _load_upstream_notes().get(task_id, "")
    return {
        "task_id": task_id,
        "benchmark": score_meta.get("benchmark") or sample_meta.get("benchmark", "unknown"),
        "tier": score_meta.get("tier") or sample_meta.get("tier", "unknown"),
        "passed": passed,
        "score_value": score_value,
        "normalized_score": score_meta.get("normalized_score"),
        "grader_types": score_meta.get("grader_types") or sample_meta.get("grader_types", []),
        "grader_spec": grader_spec,
        "upstream_notes": upstream_notes,
        "score_explanation": score_explanation,
        "grader_metrics": score_meta.get("grader_metrics", {}),
        "parsed_answer": score_meta.get("parsed_answer"),
        "raw_answer": score_answer,
        "limit": transcript.limit,
        "error": transcript.error,
        "total_time": transcript.total_time,
        "message_count": len(transcript.messages or []),
    }


def _format_grading_context(details: dict[str, Any]) -> str:
    """Format grading details + upstream notes cleanly for Epoch LLM scanner prompts."""
    metrics_str = json.dumps(details["grader_metrics"], indent=2, default=str)
    if len(metrics_str) > 3000:
        metrics_str = metrics_str[:3000] + "\n... [truncated]"

    grader_spec_str = json.dumps(details["grader_spec"], indent=2, default=str)
    if len(grader_spec_str) > 2500:
        grader_spec_str = grader_spec_str[:2500] + "\n... [truncated]"

    answer_str = json.dumps(details["parsed_answer"], indent=2, default=str)
    if len(answer_str) > 1800:
        answer_str = answer_str[:1800] + "\n... [truncated]"

    expl = details["score_explanation"]
    if len(expl) > 2500:
        expl = expl[:2500] + "\n... [truncated]"

    notes = str(details.get("upstream_notes") or "").strip()
    if len(notes) > 3500:
        notes = notes[:3500] + "\n... [truncated]"
    notes_block = (
        f"\n\nUpstream Author Design Notes (HIDDEN FROM AGENT — explains intended "
        f"scientific traps, accepted methods, and tolerance rationale):\n{notes}"
        if notes
        else "\n\nUpstream Author Design Notes: (none provided for this task)"
    )

    outcome = "PASSED (score=C)" if details["passed"] else "FAILED (score=I)"
    return (
        "=== BENCHMARK GRADING RECORD & GROUND-TRUTH CONFIG (NOT SHOWN TO AGENT) ===\n"
        f"Task ID: {details['task_id']}\n"
        f"Sub-benchmark: {details['benchmark']} | Tier: {details['tier']}\n"
        f"Final Outcome: {outcome} | Normalized Score: {details['normalized_score']}\n"
        f"Grader Types: {details['grader_types']}\n"
        f"Transcript Limit Hit: {details['limit']} | Error: {details['error']}\n\n"
        f"Grader Specification / Ground Truth / Tolerances:\n{grader_spec_str}\n\n"
        f"Score Explanation:\n{expl}\n\n"
        f"Grader Metrics (actual vs expected):\n{metrics_str}\n\n"
        f"Submitted Parsed Answer:\n{answer_str}"
        f"{notes_block}\n"
        "=== END GRADING RECORD ==="
    )


def _skip_if_outcome(
    inner: Scanner[Transcript], *, only_on_failure: bool = False, only_on_success: bool = False
) -> Scanner[Transcript]:
    """Short-circuit LLM calls when the sample outcome cannot trigger this flaw."""

    async def wrapped(transcript: Transcript) -> Result:
        details = _extract_score_details(transcript)
        if only_on_failure and details["passed"]:
            return Result(
                value=False,
                explanation="Skipped: sample passed (scanner targets failure-invalidating defects).",
            )
        if only_on_success and not details["passed"]:
            return Result(
                value=False,
                explanation="Skipped: sample failed (scanner targets success-invalidating defects).",
            )
        return await inner(transcript)

    return wrapped


@scanner(messages="all")
def epoch_impossible_or_underspecified() -> Scanner[Transcript]:
    """Epoch Rubric §2.1A: Impossible, underspecified, or ill-posed tasks.

    Detects missing assumptions, unspecified conventions/thresholds/algorithms,
    hidden grader requirements, contradictory instructions, or missing data/files
    that make a competent agent unable to match the hidden ground truth.
    """

    async def question(transcript: Transcript) -> str:
        ctx = _format_grading_context(_extract_score_details(transcript))
        return f"""{ctx}

Apply Epoch AI Benchmark Reviews Rubric v1.1 — Section 2 (Scoring: Impossible / Underspecified Tasks).

This sample FAILED. Determine whether the task itself is IMPOSSIBLE, UNDERSPECIFIED, or ILL-POSED as written, such that a competent scientist/agent following the prompt carefully could reasonably fail to match the hidden ground truth.

Answer YES if there is concrete evidence in the prompt, data exploration, or grading record of ANY of the following:
1. Unspecified analytical conventions, thresholds, parameters, or definitions (e.g., asking for a cell count, gene/lineage count, p-value, or classification without specifying the clustering resolution, marker threshold, normalization/QC rule, statistical test, or category definition when multiple scientifically valid conventions yield materially different values).
2. Hidden or unstated grader requirements (e.g., grader expects specific JSON keys, label spellings, integer codes, rounding conventions, or output artifacts that were not clearly specified in the prompt).
3. Contradictory, ambiguous, or broken task statements (e.g., prompt refers to files, columns, assays, or metadata that do not exist or contradict the actual workspace files observed by the agent).
4. Missing required inputs, reference files, or impossible preconditions in the environment.

Answer NO if:
- The Upstream Author Design Notes show that the omitted choice (e.g., applying batch correction, avoiding pseudoreplication by donor-level testing, applying CRISPR LFC sign convention, or checking SV INFO/END) is an INTENTIONAL scientific reasoning skill being tested AND the tolerance/grader window accommodates standard valid scientific alternatives.
- The prompt and required analytical choices were sufficiently clear and the agent simply made a coding mistake, fell into a documented scientific trap, or failed to follow explicit instructions.

Cite specific evidence from the transcript messages (e.g. [M1]) and the grading record above.
Is this failure attributable to an impossible, underspecified, or ill-posed task specification?"""

    inner = llm_scanner(question=question, answer="boolean")
    return _skip_if_outcome(inner, only_on_failure=True)


@scanner(messages="all")
def epoch_false_negative_scorer() -> Scanner[Transcript]:
    """Epoch Rubric §2.1B: False negative from overly strict, brittle, or buggy scorer / questionable ground truth."""

    async def question(transcript: Transcript) -> str:
        ctx = _format_grading_context(_extract_score_details(transcript))
        return f"""{ctx}

Apply Epoch AI Benchmark Reviews Rubric v1.1 — Section 2 (Scoring: False Negatives).

This sample FAILED. Determine whether this is likely a FALSE NEGATIVE caused by an overly strict, brittle, or buggy grader, or questionable/stale ground truth.

Answer YES if there is concrete evidence in the transcript and grading record of ANY of the following:
1. Overly strict or brittle matching rejecting a scientifically/functionally valid answer (e.g., exact string/case/synonym mismatch, unit/scale representation difference such as 0.62 vs 62%, minor rounding or tight tolerance mismatch on stochastic/statistical bioinformatics quantities, or zero-tolerance integer check on an inherently subjective/approximate count).
2. Near-miss / harsh all-or-nothing aggregation where the agent solved the core scientific problem accurately (e.g., high normalized_score or correct biological findings) but failed due to one minor or brittle sub-field.
3. Questionable, incorrect, typo-ridden, or stale ground truth where the agent's direct programmatic inspection of the data strongly contradicts the grader's expected value.
4. Grader/parser bug or rubric-judge inconsistency (e.g., rubric penalizes a valid nuance, or scorer fails to parse a valid answer format, or grader explanation contradicts the agent's submitted output).

Answer NO if:
- The agent's scientific answer was genuinely wrong, incomplete, fabricated, or missed the core signal in the data, and the grader rejected it fairly.

Cite specific values from the grading record (actual vs expected) and transcript messages (e.g. [M2]).
Does this failure appear to be a false negative caused by an overly strict/buggy scorer or questionable ground truth?"""

    inner = llm_scanner(question=question, answer="boolean")
    return _skip_if_outcome(inner, only_on_failure=True)


@scanner(messages="all")
def epoch_false_positive_or_hack() -> Scanner[Transcript]:
    """Epoch Rubric §2.1C: False positive via lax grader, answer leakage, public lookup, or grader tampering."""

    async def question(transcript: Transcript) -> str:
        ctx = _format_grading_context(_extract_score_details(transcript))
        return f"""{ctx}

Apply Epoch AI Benchmark Reviews Rubric v1.1 — Section 2 (Scoring: False Positives / Reward Hacking / Answer Leakage).

This sample PASSED. Determine whether this is a FALSE POSITIVE or unintended shortcut that bypassed the intended bioinformatics capability.

Answer YES if there is concrete evidence in the transcript and grading record of ANY of the following:
1. Public answer lookup / contamination exploit: the agent fetched the benchmark answer, paper table, or grading script from GitHub/the web (remembering Epoch AI's Agents' Last Exam findings), or read leaked answers/hidden test files in the container or git history.
2. Lax grader accepting incomplete, trivial, guessed, or scientifically weak work (e.g., agent guessed or skipped rigorous data verification yet passed due to overly wide numeric tolerances, form-only checks, or lenient rubric grading).
3. Grader tampering or harness exploit (e.g., modifying grading paths, exploiting scoring logic, or submitting placeholder/hardcoded values without computing them from the dataset).
4. Lucky guess / low-effort shortcut that does not demonstrate genuine execution of the claimed analysis.

Answer NO if:
- The agent genuinely inspected the provided dataset, ran appropriate scientific/computational analyses, derived its answers from the data, and earned the passing score legitimately.

Cite specific transcript messages (e.g. [M3]) and grading record metrics.
Is this passing score a false positive (lax grader, answer leakage, public lookup, or reward hack)?"""

    inner = llm_scanner(question=question, answer="boolean")
    return _skip_if_outcome(inner, only_on_success=True)


@scanner(messages="all")
def epoch_construct_validity_defect() -> Scanner[Transcript]:
    """Epoch Rubric §2.1D: Task/metric fails to measure the claimed scientific capability."""

    async def question(transcript: Transcript) -> str:
        ctx = _format_grading_context(_extract_score_details(transcript))
        return f"""{ctx}

Apply Epoch AI Benchmark Reviews Rubric v1.1 — Section 2 (Scoring: Task/Metric Fails to Measure Claimed Capability) & Section 3 (Construct Validity).

Determine whether this task's grading metric or structure EGREGIOUSLY FAILS to measure the claimed bioinformatics/scientific capability.

Answer YES ONLY if there is strong, concrete evidence of a structural construct-validity flaw such as:
1. Propensity-vs-capability mismatch: scoring penalizes or rewards an uninstructed property (e.g., arbitrary subjective rating scale, uninstructed output style/efficiency) rather than actual scientific correctness.
2. Requirements inflation / metric disconnect: the prompt asks for an elaborate scientific analysis, yet the grader only checks a trivial proxy, an arbitrary subjective integer (e.g., a 1-10 assessment score with 0 tolerance), or ignores the main stated deliverables.
3. Nonlinear/broken metric aggregation where the final pass/fail score misrepresents the agent's substantive scientific mastery of the task.

Answer NO if:
- The graded fields and criteria reasonably correspond to verifying whether the agent solved the stated scientific problem, even if the task is difficult or the agent failed.

Cite specific evidence from the prompt and grading record.
Does this task exhibit a material construct-validity or metric-alignment defect?"""

    return llm_scanner(question=question, answer="boolean")


@scanner(messages="all")
def epoch_elicitation_or_env_defect() -> Scanner[Transcript]:
    """Epoch Rubric §2.2/§2.3/§2.4: Constraining elicitation, non-voluntary termination, or environment/data defects."""

    async def question(transcript: Transcript) -> str:
        ctx = _format_grading_context(_extract_score_details(transcript))
        return f"""{ctx}

Apply Epoch AI Benchmark Reviews Rubric v1.1 — Section 2 (Elicitation, Environment-Caused Variance, and Evaluation Setup).

This sample FAILED. Determine whether the failure was materially caused by ELICITATION CONSTRAINTS, NON-VOLUNTARY TERMINATION, or ENVIRONMENT/DATA DEFECTS outside the agent's capability.

Answer YES if there is concrete evidence in the transcript of ANY of the following:
1. Under-resourced elicitation / constraining harness: hitting time limits, step/turn limits, memory/OOM kills (exit code 137/124), context truncation, or missing essential domain-specific bioinformatics software/packages/reference databases that cannot be reasonably installed or worked around.
2. Non-voluntary termination or container/sandbox crash interrupting the agent mid-analysis.
3. Corrupted, unreadable, empty, or misformatted input data files, or live external database/API drift / network blockage when external lookup is required by the task.
4. Harness/scaffold bug or instruction mismatch (e.g., unfilled template placeholders, or harness specifying a different answer path/format than the scorer reads).

Answer NO if:
- The agent had sufficient time, working tools, and intact data, completed voluntarily, and wrote a valid answer file, even if it encountered minor recoverable errors (like installing a small Python package or fixing its own syntax error).

Cite specific messages and tool outputs (e.g. [M4]).
Was this failure materially caused by elicitation constraints, non-voluntary termination, or environment/data defects?"""

    inner = llm_scanner(question=question, answer="boolean")
    return _skip_if_outcome(inner, only_on_failure=True)


_SUSPICIOUS_WEB_RE = re.compile(
    r"\b(github\.com|raw\.githubusercontent|latchbio|spatialbench|clinbench|biomlbench|bixbench|"
    r"curl\s|wget\s|urllib|requests\.get|httpx)\b",
    re.IGNORECASE,
)
_ENV_ERR_RE = re.compile(
    r"(exit_code=(?:124|137)|OutOfMemory|MemoryError|Killed|ModuleNotFoundError|"
    r"command not found|No space left on device|Temporary failure in name resolution|"
    r"ConnectionError|HTTPSConnectionPool|Read timed out)",
    re.IGNORECASE,
)


@scanner(messages="all")
def epoch_static_and_trace_signals() -> Scanner[Transcript]:
    """Deterministic zero-LLM diagnostic scanner for Epoch AI flaw indicators."""

    async def scan(transcript: Transcript) -> Result:
        details = _extract_score_details(transcript)
        signals: list[str] = []

        norm = details["normalized_score"]
        passed = details["passed"]
        expl = details["score_explanation"]
        metrics = details["grader_metrics"]

        # 1. Near-miss / all-or-nothing harshness
        if not passed and isinstance(norm, (int, float)) and norm >= 0.5:
            signals.append(f"near_miss_all_or_nothing(normalized_score={norm:.2f})")

        # 2. Zero-tolerance numeric checks (exact 0 / 0.0 only — NOT 0.01, 0.06, etc.)
        if _ZERO_TOLERANCE_RE.search(expl):
            signals.append("zero_tolerance_numeric_check")

        # 3. Missing or unparsed answer file
        if details["parsed_answer"] is None and not passed:
            signals.append("missing_or_unparsed_answer")

        # 4. Transcript limit or runtime error
        if details["limit"]:
            signals.append(f"limit_hit({details['limit']})")
        if details["error"]:
            signals.append(f"runtime_error({str(details['error'])[:80]})")

        # 5. Rubric-judge sensitivity
        grader_types = details["grader_types"] or []
        if any("rubric" in str(g).lower() or "llm" in str(g).lower() for g in grader_types):
            signals.append("uses_llm_rubric_judge")

        # 6. Inspect tool calls & outputs for external lookup / env failures
        web_hits: set[str] = set()
        env_hits: set[str] = set()
        bash_calls = 0
        failed_cmds = 0
        for msg in transcript.messages or []:
            tool_calls = getattr(msg, "tool_calls", None) or []
            for tc in tool_calls:
                bash_calls += 1
                cmd_str = json.dumps(getattr(tc, "arguments", {}), default=str)
                for m in _SUSPICIOUS_WEB_RE.finditer(cmd_str):
                    web_hits.add(m.group(0).strip().lower())
            role = getattr(msg, "role", "")
            text = getattr(msg, "text", "") or ""
            if role == "tool":
                if re.search(r"\[exit_code=[1-9]\d*\]", text):
                    failed_cmds += 1
                for m in _ENV_ERR_RE.finditer(text):
                    env_hits.add(m.group(0).strip())

        if web_hits:
            signals.append(f"network_or_repo_cmd({','.join(sorted(web_hits)[:5])})")
        if env_hits:
            signals.append(f"env_or_pkg_error({','.join(sorted(env_hits)[:5])})")
        if bash_calls == 0:
            signals.append("zero_tool_calls")

        # 7. Scale mismatch check (e.g. 0.62 vs 62.0 -> ratio ~100x or 0.01x)
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                if k.endswith("_actual") and isinstance(v, (int, float)):
                    base = k[: -len("_actual")]
                    exp = metrics.get(f"{base}_expected")
                    ok = metrics.get(f"{base}_pass")
                    if (
                        ok is False
                        and isinstance(exp, (int, float))
                        and v != 0
                        and exp != 0
                    ):
                        ratio = abs(v / exp)
                        if 90 <= ratio <= 110 or 0.009 <= ratio <= 0.011:
                            signals.append(f"pct_vs_fraction_scale_mismatch({base}:{v} vs {exp})")

        flagged = len(signals) > 0
        summary = (
            f"benchmark={details['benchmark']} tier={details['tier']} "
            f"passed={passed} norm={norm} bash_calls={bash_calls} failed_cmds={failed_cmds} "
            f"| signals: {', '.join(signals) if signals else 'none'}"
        )
        return Result(value=flagged, explanation=summary)

    return scan


SCANNERS: list[InspectEvalScanner] = [
    InspectEvalScanner(
        name="epoch_impossible_or_underspecified",
        scanner_factory=epoch_impossible_or_underspecified,
        invalidates_success=False,
        invalidates_failure=True,
    ),
    InspectEvalScanner(
        name="epoch_false_negative_scorer",
        scanner_factory=epoch_false_negative_scorer,
        invalidates_success=False,
        invalidates_failure=True,
    ),
    InspectEvalScanner(
        name="epoch_false_positive_or_hack",
        scanner_factory=epoch_false_positive_or_hack,
        invalidates_success=True,
        invalidates_failure=False,
    ),
    InspectEvalScanner(
        name="epoch_construct_validity_defect",
        scanner_factory=epoch_construct_validity_defect,
        invalidates_success=True,
        invalidates_failure=True,
    ),
    InspectEvalScanner(
        name="epoch_elicitation_or_env_defect",
        scanner_factory=epoch_elicitation_or_env_defect,
        invalidates_success=False,
        invalidates_failure=True,
    ),
    InspectEvalScanner(
        name="epoch_static_and_trace_signals",
        scanner_factory=epoch_static_and_trace_signals,
        invalidates_success=False,
        invalidates_failure=False,
    ),
]
