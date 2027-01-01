"""Prompt templates for LatchBioBench evaluations.

These templates wrap upstream LatchBio benchmark task prompts (Tier 1 JSON and
Tier 2 Harbor) with harness-appropriate submission and completion instructions
for Inspect AI agents.
"""

from __future__ import annotations

import re
from typing import Literal

LatchBioAgent = Literal["minisweagent", "claudecode", "openaicodex", "react"]
SUPPORTED_AGENTS: tuple[LatchBioAgent, ...] = (
    "minisweagent",
    "claudecode",
    "openaicodex",
    "react",
)

SYSTEM_PROMPT = "You are a helpful scientific data analysis assistant."

_UPSTREAM_COMPLETION_SIGNAL_RE = re.compile(
    r"\n*The completion signal is a standalone `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` "
    r"command\. You should always issue the completion signal after you have finished "
    r"the task and submitted the final output\.",
)

_UPSTREAM_EVAL_ANSWER_BLOCK_RE = re.compile(
    r"<EVAL_ANSWER>\s*\n(.*?)\n\s*</EVAL_ANSWER>",
    re.DOTALL,
)


def strip_upstream_completion_signal(text: str) -> str:
    """Remove upstream mini-swe-agent completion boilerplate from task text.

    Several upstream Harbor task prompts include a trailing paragraph instructing
    the agent to run ``echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT``. Stripping it
    prevents contradictory completion instructions when running non-mini-swe-agent
    harnesses (such as ``react``, ``claudecode``, or ``openaicodex``).
    """
    return _UPSTREAM_COMPLETION_SIGNAL_RE.sub("", text)


def strip_upstream_eval_answer_tags(text: str) -> str:
    """Strip upstream ``<EVAL_ANSWER>`` wrapper tags while preserving the inner schema.

    Upstream Tier 1 JSON task prompts wrap the expected answer schema in
    ``<EVAL_ANSWER>...</EVAL_ANSWER>`` XML tags intended for text-stream parsers.
    In Inspect AI, answers are read as raw JSON from ``eval_answer.json``, so
    removing the XML wrapper tags prevents agents from writing XML tags into the
    JSON answer file.
    """
    return _UPSTREAM_EVAL_ANSWER_BLOCK_RE.sub(r"\1", text)


def _validate_agent(agent: str | None) -> LatchBioAgent | None:
    if agent is None:
        return None
    if agent not in SUPPORTED_AGENTS:
        supported = ", ".join(SUPPORTED_AGENTS)
        raise ValueError(f"Unknown agent {agent!r}. Choose from: {supported}")
    return agent  # type: ignore[return-value]


def _single_step_completion_clause(agent: LatchBioAgent | None) -> str:
    if agent == "react":
        return "calling the `submit()` tool"
    if agent == "minisweagent":
        return "finishing the task by running `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`"
    if agent in ("claudecode", "openaicodex"):
        return (
            "ending your turn with a concise final response "
            "(stop taking actions once the answer file is written)"
        )
    return "finishing the task"


def _multistep_advance_instruction(agent: LatchBioAgent | None) -> str:
    if agent == "react":
        return (
            'Only AFTER `submit_answer` returns `"recorded": true`, call the `submit()` tool '
            "to advance to the next step (new data will be released on the next step)."
        )
    if agent == "minisweagent":
        return (
            'Only AFTER `submit_answer` returns `"recorded": true`, finish this step by running '
            "`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` so the evaluator advances to the "
            "next step (new data will be released on the next step)."
        )
    if agent in ("claudecode", "openaicodex"):
        return (
            'Only AFTER `submit_answer` returns `"recorded": true`, stop calling tools and '
            "return a concise final response for this step so the evaluator advances to "
            "the next step (new data will be released on the next step)."
        )
    return (
        'Only AFTER `submit_answer` returns `"recorded": true`, finish your turn for this step '
        "to advance to the next step (new data will be released on the next step)."
    )


def single_step_instructions(
    answer_file: str,
    *,
    agent: str | None = None,
) -> str:
    """Return formatting and submission instructions for single-step tasks."""
    validated_agent = _validate_agent(agent)
    completion = _single_step_completion_clause(validated_agent)
    return f"""

CRITICAL INSTRUCTIONS:
1. Do NOT wrap your analysis code in try/except blocks that hide errors. Let errors propagate so you can inspect and fix them.
2. Write your final structured JSON answer to `{answer_file}` in your working directory BEFORE {completion}.
3. The file `{answer_file}` must contain ONLY the raw JSON — a single valid JSON object with the required fields. Do NOT wrap the contents of `{answer_file}` in `<EVAL_ANSWER>` XML tags or Markdown code fences.
"""


def harbor_single_step_reminder(
    answer_file: str,
    *,
    agent: str | None = None,
) -> str:
    """Return a concise single-step answer-file reminder for Harbor prompts."""
    validated_agent = _validate_agent(agent)
    completion = _single_step_completion_clause(validated_agent)
    return (
        f"\n\nMake sure your final raw JSON object (no `<EVAL_ANSWER>` tags or "
        f"Markdown code fences) is written to `{answer_file}` "
        f"in `/workspace` before {completion}."
    )


def multistep_step_instructions(agent: str | None = None) -> str:
    """Return step submission and advancement instructions for multistep tasks."""
    validated_agent = _validate_agent(agent)
    advance = _multistep_advance_instruction(validated_agent)
    return f"""

MULTISTEP INSTRUCTIONS:
1. Analyze only the data currently available under `/workspace/data`.
2. Submit ALL required fields for the current step in **a single `submit_answer` invocation** by repeating `--field` and/or `--file` flags as needed (for example: `submit_answer --field <field1> "<value1>" --field <field2> "<value2>" --file evidence_report /tmp/report.txt`, or for single-file report tasks `submit_answer --file report /path/to/report.txt`). Do NOT split a step's fields across multiple `submit_answer` calls — the first non-empty `submit_answer` call immediately closes the step and locks in your submission even if fields or the report are missing.
3. {advance}
"""


MULTISTEP_STEP_INSTRUCTIONS = multistep_step_instructions(None)

__all__ = [
    "MULTISTEP_STEP_INSTRUCTIONS",
    "SUPPORTED_AGENTS",
    "SYSTEM_PROMPT",
    "LatchBioAgent",
    "harbor_single_step_reminder",
    "multistep_step_instructions",
    "single_step_instructions",
    "strip_upstream_completion_signal",
    "strip_upstream_eval_answer_tags",
]
