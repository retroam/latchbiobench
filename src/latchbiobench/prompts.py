"""Prompt templates for LatchBioBench evaluations."""

from __future__ import annotations

SYSTEM_PROMPT = "You are a helpful scientific data analysis assistant."


def single_step_instructions(answer_file: str) -> str:
    """Return formatting and submission instructions for single-step tasks."""
    return f"""

CRITICAL INSTRUCTIONS:
1. Do NOT wrap your analysis code in try/except blocks that hide errors. Let errors propagate so you can inspect and fix them.
2. Write your final structured JSON answer to `{answer_file}` in your working directory BEFORE calling the `submit()` tool.
3. The file `{answer_file}` must contain ONLY a single valid JSON object with the required fields.
"""


MULTISTEP_STEP_INSTRUCTIONS = """

MULTISTEP INSTRUCTIONS:
1. Analyze only the data currently available under `/workspace/data`.
2. Submit your answer for this step using the `submit_answer` CLI command (for example: `submit_answer --field <name> <value>` or `submit_answer --file <name> <path>`).
3. After `submit_answer` returns `"recorded": true`, call `submit()` to advance to the next step (new data will be released on the next step).
"""
