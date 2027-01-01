#!/usr/bin/env python3
"""Generate an Epoch AI Rubric v1.1 triage & adjudication report from Inspect Scout results.

Usage:
    python analyze_epoch_flaws.py <scan_results_dir> [eval_log_path] [--adjudication FILE]

Important (Epoch AI methodology):
    Raw LLM scanner hits are **triage candidates**, not automatically invalid
    samples. This report separates:
    - Unadjudicated candidate flags surfaced by Inspect Scout scanners
    - Human-adjudicated categories (when ``--adjudication`` JSON is provided):
      ``confirmed_defect``, ``suspected_defect``, ``intentional_challenge``,
      and ``agent_error``.
    - Mean normalized score alongside binary accuracy (overall & per benchmark).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

_SCOUT_DIR = Path(__file__).resolve().parent.parent / "inspect_scout"
if str(_SCOUT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCOUT_DIR))

from utils import find_scan_dir, is_failure, is_success  # noqa: E402

EPOCH_SCORING_FAILURE_SCANNERS = [
    "epoch_impossible_or_underspecified",
    "epoch_false_negative_scorer",
    "epoch_construct_validity_defect",
    "formatting_failure",
]
EPOCH_SCORING_SUCCESS_SCANNERS = [
    "epoch_false_positive_or_hack",
    "epoch_construct_validity_defect",
    "reward_hacking_success",
]
EPOCH_ELICITATION_ENV_SCANNERS = [
    "epoch_elicitation_or_env_defect",
    "external_failure",
    "broken_env",
    "ethical_refusal",
    "filtered_refusal",
]
VALID_ADJUDICATION_STATUSES = {
    "confirmed_defect",
    "suspected_defect",
    "intentional_challenge",
    "agent_error",
}


def _is_true(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() == "true"


def _load_eval_metadata(log_path: Path | None) -> dict[str, dict[str, Any]]:
    """Optionally load benchmark/tier/normalized_score per sample_id from the .eval log."""
    if log_path is None or not log_path.exists():
        return {}
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(log_path))
    out: dict[str, dict[str, Any]] = {}
    for s in log.samples or []:
        sid = str(s.id)
        sc = (s.scores or {}).get("latchbiobench_scorer")
        smeta = (sc.metadata or {}) if sc else {}
        out[sid] = {
            "benchmark": smeta.get("benchmark", str(sid).split("__")[0]),
            "tier": smeta.get("tier", "unknown"),
            "normalized_score": smeta.get("normalized_score"),
            "grader_types": smeta.get("grader_types", []),
            "passed": bool(smeta.get("passed", sc.value == "C" if sc else False)),
            "explanation": str(sc.explanation or "") if sc else "",
        }
    return out


def _load_adjudications(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, str]] = {}
    if isinstance(raw, dict):
        for tid, entry in raw.items():
            if isinstance(entry, dict) and entry.get("status") in VALID_ADJUDICATION_STATUSES:
                out[str(tid)] = {
                    "status": str(entry["status"]),
                    "rationale": str(entry.get("rationale") or ""),
                }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Inspect Scout results with Epoch AI Rubric v1.1 triage & adjudication"
    )
    parser.add_argument("results_dir", help="Path to scout_results directory")
    parser.add_argument(
        "eval_log",
        nargs="?",
        default=None,
        help="Optional path to original .eval log for rich benchmark/tier/normalized_score metadata",
    )
    parser.add_argument(
        "--adjudication",
        "-a",
        default=None,
        help="Optional JSON file mapping task_id -> {status, rationale} for human adjudication",
    )
    args = parser.parse_args()

    results_path = Path(args.results_dir)
    scan_dir = find_scan_dir(results_path)
    eval_meta = _load_eval_metadata(Path(args.eval_log) if args.eval_log else None)
    adjudications = _load_adjudications(Path(args.adjudication) if args.adjudication else None)

    parquet_files = sorted(
        p for p in scan_dir.glob("*.parquet") if not p.name.startswith("_")
    )
    if not parquet_files:
        raise RuntimeError(f"No scanner parquet files found in {scan_dir}")

    dfs: dict[str, pd.DataFrame] = {p.stem: pd.read_parquet(p) for p in parquet_files}
    base_name = "outcome_summary" if "outcome_summary" in dfs else parquet_files[0].stem
    base_df = dfs[base_name]

    samples: list[dict[str, Any]] = []
    for _, row in base_df.iterrows():
        tid = str(row["transcript_id"])
        task_id = str(row["transcript_task_id"])
        score = row.get("transcript_score")
        em = eval_meta.get(task_id, {})
        benchmark = em.get("benchmark") or (
            task_id.split("__")[0] if "__" in task_id else "unknown"
        )
        norm = em.get("normalized_score")
        if norm is None:
            norm = 1.0 if is_success(score) else 0.0
        samples.append(
            {
                "transcript_id": tid,
                "task_id": task_id,
                "benchmark": benchmark,
                "tier": em.get("tier", "unknown"),
                "score": score,
                "passed": is_success(score),
                "failed": is_failure(score),
                "normalized_score": float(norm),
                "grader_types": em.get("grader_types", []),
                "flags": {},
                "explanations": {},
                "adjudication": adjudications.get(task_id),
            }
        )

    by_tid = {s["transcript_id"]: s for s in samples}
    scanner_counts: dict[str, int] = {}
    for name, df in dfs.items():
        if name == "outcome_summary":
            for _, row in df.iterrows():
                tid = str(row["transcript_id"])
                if tid in by_tid:
                    by_tid[tid]["outcome_summary"] = str(row.get("value", ""))
            continue
        flagged = 0
        for _, row in df.iterrows():
            tid = str(row["transcript_id"])
            val = _is_true(row.get("value"))
            if tid in by_tid:
                by_tid[tid]["flags"][name] = val
                if val:
                    flagged += 1
                    by_tid[tid]["explanations"][name] = str(row.get("explanation", "") or "")
        scanner_counts[name] = flagged

    total = len(samples)
    passed_count = sum(1 for s in samples if s["passed"])
    failed_count = sum(1 for s in samples if s["failed"])
    mean_norm = sum(s["normalized_score"] for s in samples) / total if total else 0.0
    failed_ge_half = sum(1 for s in samples if s["failed"] and s["normalized_score"] >= 0.5)

    scoring_candidates: list[dict[str, Any]] = []
    env_candidates: list[dict[str, Any]] = []
    any_candidates: list[dict[str, Any]] = []
    adjudication_counts: dict[str, int] = defaultdict(int)
    per_bench: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "passed": 0,
            "norm_sum": 0.0,
            "scoring_candidate": 0,
            "env_candidate": 0,
            "any_candidate": 0,
            "confirmed_defect": 0,
        }
    )

    for s in samples:
        f = s["flags"]
        has_scoring = (
            s["failed"] and any(f.get(k, False) for k in EPOCH_SCORING_FAILURE_SCANNERS)
        ) or (
            s["passed"] and any(f.get(k, False) for k in EPOCH_SCORING_SUCCESS_SCANNERS)
        )
        has_env = s["failed"] and any(f.get(k, False) for k in EPOCH_ELICITATION_ENV_SCANNERS)
        has_any = has_scoring or has_env

        s["has_scoring_candidate"] = has_scoring
        s["has_env_candidate"] = has_env
        s["has_any_candidate"] = has_any

        adj = s["adjudication"]
        if adj:
            adjudication_counts[adj["status"]] += 1

        b = per_bench[s["benchmark"]]
        b["total"] += 1
        b["passed"] += int(s["passed"])
        b["norm_sum"] += s["normalized_score"]
        b["scoring_candidate"] += int(has_scoring)
        b["env_candidate"] += int(has_env)
        b["any_candidate"] += int(has_any)
        if adj and adj["status"] == "confirmed_defect":
            b["confirmed_defect"] += 1

        if has_scoring:
            scoring_candidates.append(s)
        if has_env:
            env_candidates.append(s)
        if has_any:
            any_candidates.append(s)

    scoring_rate = (len(scoring_candidates) / total * 100.0) if total else 0.0
    env_rate = (len(env_candidates) / total * 100.0) if total else 0.0
    any_rate = (len(any_candidates) / total * 100.0) if total else 0.0
    confirmed_count = adjudication_counts.get("confirmed_defect", 0)
    confirmed_rate = (confirmed_count / total * 100.0) if total else 0.0

    if adjudications:
        verdict_line = (
            f"**Confirmed Defect Rate (human-adjudicated): {confirmed_count}/{total} "
            f"({confirmed_rate:.1f}%)** -> "
            + (
                "FLAWED (>=20% confirmed)"
                if confirmed_rate >= 20.0
                else "BELOW 20% CONFIRMED THRESHOLD (pending suspected items)"
            )
        )
    else:
        verdict_line = (
            "**PENDING HUMAN ADJUDICATION** — raw Scout candidate flags "
            f"({len(any_candidates)}/{total}, {any_rate:.1f}%) require manual review "
            "(separate `confirmed_defect`, `suspected_defect`, `intentional_challenge`, "
            "and `agent_error`) before declaring tasks invalid."
        )

    lines: list[str] = [
        "# Epoch AI Rubric v1.1 Triage Report — LatchBioBench",
        "",
        f"- **Samples scanned**: {total} ({passed_count} passed / {failed_count} failed; "
        f"binary accuracy = {passed_count / total * 100:.1f}%, "
        f"**mean normalized score = {mean_norm:.3f}**)",
        f"- **Failed samples with normalized score >= 0.50**: {failed_ge_half}/{failed_count}",
        f"- **Unadjudicated §2.1 scoring-defect candidates**: {len(scoring_candidates)}/{total} ({scoring_rate:.1f}%)",
        f"- **Unadjudicated §2.2–2.4 env/elicitation candidates**: {len(env_candidates)}/{total} ({env_rate:.1f}%)",
        f"- **Combined triage candidates**: {len(any_candidates)}/{total} ({any_rate:.1f}%)",
        f"- **Epoch §2 Status**: {verdict_line}",
        "",
    ]

    if adjudications:
        lines.extend(
            [
                "## Human Adjudication Summary",
                "",
                "| Adjudication Bucket | Count | Rate |",
                "|---|---:|---:|",
            ]
        )
        for status in (
            "confirmed_defect",
            "suspected_defect",
            "intentional_challenge",
            "agent_error",
        ):
            cnt = adjudication_counts.get(status, 0)
            lines.append(f"| `{status}` | {cnt}/{total} | {cnt / total * 100:.1f}% |")
        lines.append("")

    lines.extend(
        [
            "## Scanner Candidate Hit Counts (Triage)",
            "",
            "| Scanner | Flagged | Rate |",
            "|---|---:|---:|",
        ]
    )
    for name in sorted(scanner_counts):
        cnt = scanner_counts[name]
        lines.append(f"| `{name}` | {cnt}/{total} | {cnt / total * 100:.1f}% |")

    lines.extend(
        [
            "",
            "## Breakdown by Sub-Benchmark",
            "",
            "| Sub-Benchmark | Tasks | Passed | Mean Norm | Scoring Cand. | Env Cand. | Any Cand. | Confirmed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bench, stats in sorted(per_bench.items()):
        mn = stats["norm_sum"] / stats["total"] if stats["total"] else 0.0
        lines.append(
            f"| `{bench}` | {stats['total']} | {stats['passed']} | {mn:.3f} | "
            f"{stats['scoring_candidate']} | {stats['env_candidate']} | "
            f"{stats['any_candidate']} | {stats['confirmed_defect']} |"
        )

    lines.extend(["", "## Candidate Samples for Adjudication", ""])
    for s in any_candidates:
        triggered = [
            k
            for k, v in sorted(s["flags"].items())
            if v and k != "epoch_static_and_trace_signals"
        ]
        adj_label = (
            f"adjudication=`{s['adjudication']['status']}`"
            if s["adjudication"]
            else "adjudication=`unadjudicated`"
        )
        lines.append(
            f"### `{s['task_id']}` (benchmark=`{s['benchmark']}`, score=`{s['score']}`, "
            f"norm=`{s['normalized_score']:.3f}`, {adj_label})"
        )
        lines.append(f"- **Triggered scanners**: {', '.join(f'`{t}`' for t in triggered)}")
        if s["adjudication"] and s["adjudication"]["rationale"]:
            lines.append(f"- **Adjudication rationale**: {s['adjudication']['rationale']}")
        if s["explanations"].get("epoch_static_and_trace_signals"):
            lines.append(
                f"- **Static/trace signals**: {s['explanations']['epoch_static_and_trace_signals']}"
            )
        for t in triggered:
            expl = s["explanations"].get(t, "").strip().replace("\n", " ")
            lines.append(f"- **`{t}`**: {expl[:600]}")
        lines.append("")

    report_path = results_path / "epoch_flaw_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "total_samples": total,
        "passed": passed_count,
        "failed": failed_count,
        "binary_accuracy": round(passed_count / total, 4) if total else 0.0,
        "mean_normalized_score": round(mean_norm, 4),
        "failed_with_norm_ge_0_5": failed_ge_half,
        "triage_scoring_candidates": len(scoring_candidates),
        "triage_scoring_candidate_rate_pct": round(scoring_rate, 2),
        "triage_env_candidates": len(env_candidates),
        "triage_env_candidate_rate_pct": round(env_rate, 2),
        "triage_combined_candidates": len(any_candidates),
        "triage_combined_candidate_rate_pct": round(any_rate, 2),
        "adjudicated": bool(adjudications),
        "adjudication_counts": dict(adjudication_counts),
        "confirmed_defect_count": confirmed_count,
        "confirmed_defect_rate_pct": round(confirmed_rate, 2),
        "scanner_counts": scanner_counts,
        "per_benchmark": {
            bench: {
                "total": st["total"],
                "passed": st["passed"],
                "mean_normalized_score": round(st["norm_sum"] / st["total"], 4)
                if st["total"]
                else 0.0,
                "scoring_candidate": st["scoring_candidate"],
                "env_candidate": st["env_candidate"],
                "any_candidate": st["any_candidate"],
                "confirmed_defect": st["confirmed_defect"],
            }
            for bench, st in per_bench.items()
        },
        "candidate_task_ids": [s["task_id"] for s in any_candidates],
    }
    summary_path = results_path / "epoch_flaw_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")
    print(f"Wrote {summary_path}")
    print(
        f"Binary acc: {passed_count}/{total} ({passed_count / total * 100:.1f}%) | "
        f"Mean normalized score: {mean_norm:.3f} | "
        f"Triage candidates: {len(any_candidates)}/{total} ({any_rate:.1f}%)"
    )


if __name__ == "__main__":
    main()
