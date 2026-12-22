"""Inspect-native LLM rubric grader for LatchBioBench rubric tasks.

Evaluates binary rubric criteria (with positive or negative ``score_delta``
weights and optional multistep ``steps_applied`` scoping) using an Inspect
model (bound via ``--model-role grader=<provider/model>`` or an explicit
``rubric_model`` parameter).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, Model

from latchbiobench.graders.base import GraderResult, configuration_error_result

RUBRIC_SYSTEM_PROMPT = """You are a strict, impartial scientific evaluation judge.
You will be given an agent's submitted answer and a single binary grading criterion.
Determine whether the submitted answer satisfies the criterion based ONLY on what is
explicitly written in the answer. Do not infer unstated facts or give benefit of the doubt.

Respond with a brief one-sentence justification followed on its own final line by:
VERDICT: YES
or
VERDICT: NO
"""

_VERDICT_RE = re.compile(r"^\s*VERDICT\s*:\s*(YES|NO)\s*$", re.IGNORECASE | re.MULTILINE)


def _extract_rubric_text(
    agent_answer: dict[str, Any],
    answer_field: str | None,
    steps_applied: list[int] | None,
    truncation_length: int | None,
) -> tuple[str | None, str | None]:
    """Extract the answer text targeted by a rubric criterion."""
    if steps_applied:
        parts: list[str] = []
        for step_idx in steps_applied:
            step_key = f"step_{step_idx}"
            step_obj = agent_answer.get(step_key)
            if not isinstance(step_obj, dict):
                continue
            val = step_obj.get(answer_field) if answer_field else step_obj
            if val is not None:
                text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                parts.append(f"[Step {step_idx}]\n{text}")
        if not parts:
            return None, (
                f"Missing step answer for field {answer_field!r} in steps {steps_applied}"
            )
        combined = "\n\n".join(parts)
    else:
        if answer_field:
            if answer_field not in agent_answer:
                return None, f"Agent answer missing required rubric field: {answer_field}"
            val = agent_answer[answer_field]
        else:
            val = agent_answer
        if val is None:
            return None, f"Rubric field {answer_field!r} is null"
        combined = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)

    if truncation_length is not None and truncation_length > 0:
        combined = combined[:truncation_length]
    return combined, None


def _parse_verdict(text: str) -> bool | None:
    matches = _VERDICT_RE.findall(text)
    if not matches:
        return None
    return matches[-1].upper() == "YES"


async def _judge_criterion(
    model: Model,
    answer_text: str,
    description: str,
    criterion_idx: int,
) -> tuple[bool, str]:
    prompt = (
        f"## Criterion #{criterion_idx + 1}\n{description}\n\n"
        f"## Agent Submitted Answer\n{answer_text}\n\n"
        "Does the Agent Submitted Answer satisfy this criterion? "
        "End with `VERDICT: YES` or `VERDICT: NO`."
    )
    output = await model.generate(
        [
            ChatMessageSystem(content=RUBRIC_SYSTEM_PROMPT),
            ChatMessageUser(content=prompt),
        ]
    )
    completion = output.completion or ""
    verdict = _parse_verdict(completion)
    if verdict is None:
        return False, f"Unparseable judge response (failing closed): {completion[:200]}"
    return verdict, completion.strip()


async def evaluate_rubric(
    agent_answer: dict[str, Any],
    config: dict[str, Any],
    *,
    judge_model: Model | None = None,
    max_concurrency: int = 8,
) -> GraderResult:
    """Evaluate a LatchBio rubric grader configuration asynchronously using Inspect."""
    if not isinstance(config, dict):
        return configuration_error_result(
            agent_answer, "Rubric Grader", "config must be an object"
        )
    criteria = config.get("criteria")
    if not isinstance(criteria, list) or not criteria:
        return configuration_error_result(
            agent_answer, "Rubric Grader", "criteria must be a non-empty list"
        )

    answer_field = config.get("answer_field")
    if answer_field is not None and not isinstance(answer_field, str):
        return configuration_error_result(
            agent_answer, "Rubric Grader", "answer_field must be a string"
        )

    passing_threshold = float(config.get("passing_reward_threshold", 1.0))
    truncation_length = config.get("truncation_length")
    trunc_int = int(truncation_length) if isinstance(truncation_length, int) else None

    if not isinstance(agent_answer, dict):
        return GraderResult(
            passed=False,
            metrics={},
            reasoning="Rubric Grader: FAIL\n\n  x Agent answer must be an object",
            agent_answer=None,
            score=0.0,
        )

    if judge_model is None:
        return configuration_error_result(
            agent_answer,
            "Rubric Grader",
            "No judge model configured for rubric grading. Bind --model-role grader=<provider/model> "
            "or pass rubric_model=<provider/model>.",
        )
    model = judge_model

    max_possible = sum(
        float(c.get("score_delta", 1.0))
        for c in criteria
        if isinstance(c, dict) and float(c.get("score_delta", 1.0)) > 0.0
    )
    if max_possible <= 0.0:
        return configuration_error_result(
            agent_answer,
            "Rubric Grader",
            "rubric criteria must have positive total score_delta",
        )

    sem = asyncio.Semaphore(max_concurrency)

    async def _eval_one(idx: int, crit: dict[str, Any]) -> dict[str, Any]:
        desc = str(crit.get("description", ""))
        delta = float(crit.get("score_delta", 1.0))
        steps_applied = crit.get("steps_applied")
        if not isinstance(steps_applied, list):
            steps_applied = None

        text, extract_err = _extract_rubric_text(
            agent_answer, answer_field, steps_applied, trunc_int
        )
        if text is None:
            return {
                "index": idx,
                "description": desc,
                "score_delta": delta,
                "met": False,
                "awarded": 0.0,
                "justification": extract_err or "Missing answer",
            }
        async with sem:
            met, justification = await _judge_criterion(model, text, desc, idx)
        return {
            "index": idx,
            "description": desc,
            "score_delta": delta,
            "met": met,
            "awarded": delta if met else 0.0,
            "justification": justification,
        }

    criterion_results = await asyncio.gather(
        *[_eval_one(i, c) for i, c in enumerate(criteria)]
    )

    raw_points = sum(float(r["awarded"]) for r in criterion_results)
    normalized = max(0.0, min(1.0, raw_points / max_possible))
    passed = normalized >= passing_threshold

    lines = [
        (
            f"Rubric Grader ({answer_field or 'answer'}): {'PASS' if passed else 'FAIL'} "
            f"(score={normalized:.3f}, threshold={passing_threshold:.3f}, "
            f"raw={raw_points:.2f}/{max_possible:.2f})"
        ),
    ]
    for r in criterion_results:
        mark = "+" if r["met"] else "x"
        lines.append(
            f"  {mark} [delta={r['score_delta']:+.2f}] {r['description'][:120]}"
        )

    return GraderResult(
        passed=passed,
        metrics={
            "type": "rubric",
            "answer_field": answer_field,
            "raw_points": raw_points,
            "max_possible": max_possible,
            "normalized_score": normalized,
            "passing_reward_threshold": passing_threshold,
            "criteria_met": sum(1 for r in criterion_results if r["met"]),
            "criteria_total": len(criterion_results),
            "criteria_results": criterion_results,
            "judge_model": str(model),
        },
        reasoning="\n".join(lines),
        agent_answer=agent_answer,
        score=normalized,
        score_max=1.0,
    )
