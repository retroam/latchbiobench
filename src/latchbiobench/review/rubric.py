"""TOML rubric definitions and typed review result models for LatchBioBench."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from latchbiobench.data_manifest import PACKAGE_DIR

ReviewOutcome = Literal["pass", "fail", "not_applicable", "error"]
CriterionSeverity = Literal["critical", "major", "minor"]
JudgeMode = Literal["batch", "individual"]
LintSeverity = Literal["error", "warning"]

VALID_OUTCOMES: frozenset[str] = frozenset({"pass", "fail", "not_applicable", "error"})
VALID_JUDGE_OUTCOMES: frozenset[str] = frozenset({"pass", "fail", "not_applicable"})
VALID_SEVERITIES: frozenset[str] = frozenset({"critical", "major", "minor"})
VALID_MODES: frozenset[str] = frozenset({"batch", "individual"})

RUBRICS_DIR = PACKAGE_DIR / "rubrics"
DEFAULT_TASK_RUBRIC_PATH = RUBRICS_DIR / "inspect_eval_task_review.toml"
DEFAULT_SUBMISSION_RUBRIC_PATH = RUBRICS_DIR / "inspect_eval_submission.toml"


@dataclass(frozen=True)
class ReviewCriterion:
    """One rubric criterion evaluated by the LLM pre-review judge."""

    id: str
    title: str
    description: str
    severity: CriterionSeverity = "major"
    applicable_when: str | None = None

    def is_applicable(self, record: dict[str, Any]) -> bool:
        """Return whether this criterion applies to the given task record."""
        cond = (self.applicable_when or "").strip().lower()
        if not cond or cond == "always":
            return True
        if cond == "uses_rubric":
            return bool(record.get("uses_rubric"))
        if cond == "is_multistep":
            return bool(record.get("is_multistep"))
        if cond == "deterministic_only":
            return not bool(record.get("uses_rubric"))
        if cond == "has_notes":
            return bool(str(record.get("notes") or "").strip())
        if cond == "tier1":
            return str(record.get("tier") or "") == "tier1_json"
        if cond == "tier2":
            return str(record.get("tier") or "").startswith("tier2_")
        return True


@dataclass(frozen=True)
class ReviewRubric:
    """Parsed TOML review rubric containing ordered criteria."""

    name: str
    version: str
    description: str
    criteria: tuple[ReviewCriterion, ...]
    default_mode: JudgeMode = "batch"
    source_path: Path | None = None

    def select_criteria(self, criterion_ids: list[str] | None = None) -> ReviewRubric:
        """Return a filtered rubric keeping only the requested criterion IDs."""
        if not criterion_ids:
            return self
        requested = {cid.strip() for cid in criterion_ids if cid.strip()}
        known = {c.id for c in self.criteria}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(
                f"Unknown rubric criterion ID(s): {', '.join(unknown)}. "
                f"Available: {', '.join(c.id for c in self.criteria)}"
            )
        selected = tuple(c for c in self.criteria if c.id in requested)
        return ReviewRubric(
            name=self.name,
            version=self.version,
            description=self.description,
            criteria=selected,
            default_mode=self.default_mode,
            source_path=self.source_path,
        )


@dataclass(frozen=True)
class LintFinding:
    """One deterministic static check finding for a task."""

    rule_id: str
    rule_name: str
    severity: LintSeverity
    message: str
    task_id: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dict."""
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "severity": self.severity,
            "message": self.message,
            "task_id": self.task_id,
        }


@dataclass(frozen=True)
class TaskLintResult:
    """Deterministic static lint summary for one LatchBioBench task."""

    task_id: str
    benchmark: str
    tier: str
    findings: tuple[LintFinding, ...] = ()

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize lint result to a JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "benchmark": self.benchmark,
            "tier": self.tier,
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class CriterionJudgment:
    """Structured LLM judge verdict for one rubric criterion."""

    criterion_id: str
    title: str
    severity: CriterionSeverity
    outcome: ReviewOutcome
    explanation: str
    attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialize criterion judgment to a JSON-compatible dict."""
        return {
            "id": self.criterion_id,
            "title": self.title,
            "severity": self.severity,
            "outcome": self.outcome,
            "explanation": self.explanation,
            "attempts": self.attempts,
        }


@dataclass(frozen=True)
class TaskReviewResult:
    """Full pre-human review output for one task (or submission package)."""

    task_id: str
    benchmark: str
    tier: str
    judgments: tuple[CriterionJudgment, ...]
    summary: str = ""
    lint_result: TaskLintResult | None = None
    error: str | None = None

    @property
    def failed_judgments(self) -> tuple[CriterionJudgment, ...]:
        return tuple(j for j in self.judgments if j.outcome == "fail")

    @property
    def error_judgments(self) -> tuple[CriterionJudgment, ...]:
        return tuple(j for j in self.judgments if j.outcome == "error")

    @property
    def passed_count(self) -> int:
        return sum(1 for j in self.judgments if j.outcome == "pass")

    @property
    def failed_count(self) -> int:
        return len(self.failed_judgments)

    @property
    def na_count(self) -> int:
        return sum(1 for j in self.judgments if j.outcome == "not_applicable")

    @property
    def error_count(self) -> int:
        return len(self.error_judgments)

    @property
    def applicable_count(self) -> int:
        return sum(1 for j in self.judgments if j.outcome != "not_applicable")

    @property
    def pass_rate(self) -> float:
        denom = self.applicable_count
        if denom == 0:
            return 1.0
        return self.passed_count / denom

    @property
    def status(self) -> Literal["pass", "fail", "error"]:
        if self.error or self.error_count > 0:
            return "error"
        if self.failed_count > 0:
            return "fail"
        return "pass"

    def fails_severity_gate(self, fail_on: Literal["critical", "major", "any", "none"]) -> bool:
        """Return whether this task fails the requested CI severity gate."""
        if fail_on == "none":
            return False
        if self.error or self.error_count > 0:
            return True
        if fail_on == "any":
            return self.failed_count > 0
        if fail_on == "major":
            return any(j.severity in ("critical", "major") for j in self.failed_judgments)
        return any(j.severity == "critical" for j in self.failed_judgments)

    def to_dict(self) -> dict[str, Any]:
        """Serialize task review result to a JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "benchmark": self.benchmark,
            "tier": self.tier,
            "status": self.status,
            "pass_rate": round(self.pass_rate, 4),
            "counts": {
                "pass": self.passed_count,
                "fail": self.failed_count,
                "not_applicable": self.na_count,
                "error": self.error_count,
            },
            "summary": self.summary,
            "error": self.error,
            "criteria": [j.to_dict() for j in self.judgments],
            "lint": self.lint_result.to_dict() if self.lint_result is not None else None,
        }


@dataclass(frozen=True)
class ReviewReport:
    """Aggregate pre-human LLM review report across all selected tasks."""

    rubric_name: str
    rubric_version: str
    model: str
    mode: JudgeMode
    created_at: str
    results: tuple[TaskReviewResult, ...] = field(default_factory=tuple)
    submission_result: TaskReviewResult | None = None

    @property
    def total_tasks(self) -> int:
        return len(self.results)

    @property
    def passed_tasks(self) -> int:
        return sum(1 for r in self.results if r.status == "pass")

    @property
    def failed_tasks(self) -> int:
        return sum(1 for r in self.results if r.status == "fail")

    @property
    def error_tasks(self) -> int:
        return sum(1 for r in self.results if r.status == "error")

    def criterion_stats(self) -> list[dict[str, Any]]:
        """Compute pass/fail/N/A/error counts per criterion across all tasks."""
        ordered_ids: list[str] = []
        meta: dict[str, tuple[str, CriterionSeverity]] = {}
        counts: dict[str, dict[str, int]] = {}
        for res in self.results:
            for j in res.judgments:
                if j.criterion_id not in counts:
                    ordered_ids.append(j.criterion_id)
                    meta[j.criterion_id] = (j.title, j.severity)
                    counts[j.criterion_id] = {
                        "pass": 0,
                        "fail": 0,
                        "not_applicable": 0,
                        "error": 0,
                    }
                counts[j.criterion_id][j.outcome] += 1

        rows: list[dict[str, Any]] = []
        for cid in ordered_ids:
            c = counts[cid]
            title, sev = meta[cid]
            applicable = c["pass"] + c["fail"] + c["error"]
            rate = (c["pass"] / applicable) if applicable > 0 else 1.0
            rows.append(
                {
                    "id": cid,
                    "title": title,
                    "severity": sev,
                    "pass": c["pass"],
                    "fail": c["fail"],
                    "not_applicable": c["not_applicable"],
                    "error": c["error"],
                    "pass_rate": round(rate, 4),
                }
            )
        return rows

    def benchmark_stats(self) -> list[dict[str, Any]]:
        """Compute task-level pass/fail/error counts grouped by benchmark."""
        grouped: dict[str, dict[str, int]] = {}
        for res in self.results:
            bucket = grouped.setdefault(
                res.benchmark,
                {"total": 0, "pass": 0, "fail": 0, "error": 0},
            )
            bucket["total"] += 1
            bucket[res.status] += 1
        return [{"benchmark": bench, **vals} for bench, vals in grouped.items()]

    def fails_gate(self, fail_on: Literal["critical", "major", "any", "none"]) -> bool:
        """Return True if any task (or submission review) fails the severity gate."""
        if fail_on == "none":
            return False
        if any(r.fails_severity_gate(fail_on) for r in self.results):
            return True
        return self.submission_result is not None and self.submission_result.fails_severity_gate(
            fail_on
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize full report to a JSON-compatible dictionary."""
        return {
            "rubric": {
                "name": self.rubric_name,
                "version": self.rubric_version,
            },
            "model": self.model,
            "mode": self.mode,
            "created_at": self.created_at,
            "summary": {
                "total_tasks": self.total_tasks,
                "passed_tasks": self.passed_tasks,
                "failed_tasks": self.failed_tasks,
                "error_tasks": self.error_tasks,
            },
            "criterion_stats": self.criterion_stats(),
            "benchmark_stats": self.benchmark_stats(),
            "submission_review": (
                self.submission_result.to_dict() if self.submission_result is not None else None
            ),
            "tasks": [r.to_dict() for r in self.results],
        }


def load_rubric(path: Path | str | None = None) -> ReviewRubric:
    """Load and validate a TOML review rubric file."""
    rubric_path = Path(path) if path is not None else DEFAULT_TASK_RUBRIC_PATH
    if not rubric_path.is_file():
        raise FileNotFoundError(f"Rubric file not found: {rubric_path}")

    raw = tomllib.loads(rubric_path.read_text(encoding="utf-8"))
    header = raw.get("rubric")
    if not isinstance(header, dict):
        raise ValueError(f"Rubric {rubric_path} must define a [rubric] header table.")

    name = str(header.get("name") or rubric_path.stem).strip()
    version = str(header.get("version") or "1.0").strip()
    description = str(header.get("description") or "").strip()
    raw_mode = str(header.get("default_mode") or "batch").strip().lower()
    if raw_mode not in VALID_MODES:
        raise ValueError(
            f"Invalid rubric default_mode {raw_mode!r} in {rubric_path}; "
            f"expected one of: {', '.join(sorted(VALID_MODES))}"
        )
    default_mode: JudgeMode = "individual" if raw_mode == "individual" else "batch"

    raw_criteria = raw.get("criterion")
    if not isinstance(raw_criteria, list) or not raw_criteria:
        raise ValueError(f"Rubric {rubric_path} must define at least one [[criterion]] entry.")

    seen_ids: set[str] = set()
    criteria: list[ReviewCriterion] = []
    for idx, entry in enumerate(raw_criteria):
        if not isinstance(entry, dict):
            raise ValueError(f"Criterion #{idx + 1} in {rubric_path} must be a TOML table.")
        cid = str(entry.get("id") or "").strip()
        if not cid:
            raise ValueError(f"Criterion #{idx + 1} in {rubric_path} is missing a non-empty 'id'.")
        if cid in seen_ids:
            raise ValueError(f"Duplicate criterion id {cid!r} in {rubric_path}.")
        seen_ids.add(cid)

        title = str(entry.get("title") or cid).strip()
        desc = str(entry.get("description") or "").strip()
        if not desc:
            raise ValueError(f"Criterion {cid!r} in {rubric_path} is missing a description.")

        raw_sev = str(entry.get("severity") or "major").strip().lower()
        if raw_sev not in VALID_SEVERITIES:
            raise ValueError(
                f"Invalid severity {raw_sev!r} for criterion {cid!r} in {rubric_path}; "
                f"expected one of: {', '.join(sorted(VALID_SEVERITIES))}"
            )
        severity: CriterionSeverity = (
            "critical" if raw_sev == "critical" else "minor" if raw_sev == "minor" else "major"
        )
        applicable_when_raw = entry.get("applicable_when")
        applicable_when = (
            str(applicable_when_raw).strip() if applicable_when_raw is not None else None
        )
        criteria.append(
            ReviewCriterion(
                id=cid,
                title=title,
                description=desc,
                severity=severity,
                applicable_when=applicable_when,
            )
        )

    return ReviewRubric(
        name=name,
        version=version,
        description=description,
        criteria=tuple(criteria),
        default_mode=default_mode,
        source_path=rubric_path,
    )
