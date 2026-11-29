"""Safe report serialization and output writer for JSON and Markdown formats.

Restricts all writes to a fixed ``outputs/`` directory using ``pathlib`` and
prevents path traversal or user-controlled file paths.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from prompt_automation.exceptions import ReportWriteError
from prompt_automation.schemas.common import TaskReport
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.schemas.quantum import CriticalityComparison, QuantumReport

_TASK_FILENAMES: dict[str, str] = {
    "ecommerce": "task1_ecommerce",
    "medical": "task2_medical",
    "quantum": "task3_quantum",
}
_SAFE_STEM_RE = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class ReportPaths:
    """Paths to the written JSON and Markdown report files."""

    json_path: Path
    markdown_path: Path


def _resolve_safe_stem(task_name: str) -> str:
    """Map a task identifier to a fixed, traversal-safe output file stem."""
    stem = _TASK_FILENAMES.get(task_name)
    if stem is None or not _SAFE_STEM_RE.match(stem):
        raise ReportWriteError(f"Unsupported or unsafe task output name: {task_name!r}")
    return stem


def _validate_target_path(base_dir: Path, filename: str) -> Path:
    """Resolve and verify that the target file stays strictly inside ``base_dir``."""
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / filename).resolve()
    if candidate.parent != resolved_base:
        raise ReportWriteError(
            "Path traversal detected while resolving output file path."
        )
    return candidate


def _render_list(items: list[str]) -> list[str]:
    """Render a bulleted Markdown list."""
    return [f"- {item}" for item in items]


def _render_criticality_comparison(section: CriticalityComparison) -> list[str]:
    """Render one criticality comparison table for the quantum report."""
    lines = [
        f"### {section.criticality.value.title()} Criticality",
        "",
        f"**Verdict:** {section.verdict}",
        "",
        "| Dimension | Classical / Modern AI | Current Quantum Computing |",
        "| --- | --- | --- |",
    ]
    for point in section.comparisons:
        dim = point.dimension.replace("|", "\\|")
        ai_val = point.ai_assessment.replace("|", "\\|")
        q_val = point.quantum_assessment.replace("|", "\\|")
        lines.append(f"| {dim} | {ai_val} | {q_val} |")
    lines.append("")
    return lines


def _render_ecommerce_body(report: EcommerceReport) -> list[str]:
    """Render task-specific Markdown sections for EcommerceReport."""
    lines = [
        f"**Feasible:** {'Yes' if report.is_feasible else 'No'}",
        "",
        "## Feasibility Rationale",
        "",
        report.feasibility_rationale,
        "",
        "## Concrete Use Cases",
        "",
        *_render_list(report.use_cases),
        "",
        "## Key Risks",
        "",
    ]
    for risk in report.risks:
        lines.append(
            f"- **[{risk.severity.value.upper()}]** {risk.description} "
            f"— *Mitigation:* {risk.mitigation}"
        )
    lines.extend(
        [
            "",
            "## Recommended Mitigations",
            "",
            *_render_list(report.mitigations),
            "",
            "## Human-in-the-Loop Recommendation",
            "",
            report.human_in_the_loop_recommendation,
            "",
        ]
    )
    return lines


def _render_medical_body(report: MedicalReport) -> list[str]:
    """Render task-specific Markdown sections for MedicalReport."""
    lines = [
        f"> **Clinical Safety Notice:** {report.disclaimer}",
        "",
        f"- **Autonomous Action Safe Today:** {'Yes' if report.is_feasible_autonomous else 'No'}",
        f"- **Decision Support Feasible:** {'Yes' if report.is_feasible_decision_support else 'No'}",
        "",
        "## Safety Verdict",
        "",
        report.safety_verdict,
        "",
        "## Pros (5)",
        "",
        *_render_list(report.pros),
        "",
        "## Cons (5)",
        "",
        *_render_list(report.cons),
        "",
        "## Clinical & Regulatory Risks",
        "",
    ]
    for risk in report.risks:
        lines.append(
            f"- **[{risk.severity.value.upper()}]** {risk.description} "
            f"— *Mitigation:* {risk.mitigation}"
        )
    lines.extend(
        [
            "",
            "## Required Mitigations",
            "",
            *_render_list(report.mitigations),
            "",
            "## Applicable Compliance Frameworks",
            "",
            *_render_list(report.compliance_frameworks),
            "",
        ]
    )
    return lines


def _render_quantum_body(report: QuantumReport) -> list[str]:
    """Render task-specific Markdown sections for QuantumReport."""
    lines = [
        f"> **Technology State:** {report.technology_state_note}",
        "",
        "## Criticality-Tier Comparison (AI vs. Quantum)",
        "",
        *_render_criticality_comparison(report.low_criticality),
        *_render_criticality_comparison(report.medium_criticality),
        *_render_criticality_comparison(report.high_criticality),
        "## Overall Recommendation",
        "",
        report.overall_recommendation,
        "",
    ]
    return lines


def render_markdown(report: TaskReport) -> str:
    """Format any validated TaskReport subclass into a structured Markdown document."""
    lines = [
        f"# Task Report: {report.task_name.title()}",
        "",
        f"- **Task:** `{report.task_name}`",
        f"- **Criticality:** `{report.criticality.value}`",
        f"- **Model Used:** `{report.model_used}`",
        f"- **Prompt Version:** `{report.prompt_version}`",
        f"- **Human Review Required:** `{report.human_review_required}`",
        "",
        "## Executive Summary",
        "",
        report.summary,
        "",
    ]

    if isinstance(report, EcommerceReport):
        lines.extend(_render_ecommerce_body(report))
    elif isinstance(report, MedicalReport):
        lines.extend(_render_medical_body(report))
    elif isinstance(report, QuantumReport):
        lines.extend(_render_quantum_body(report))

    lines.extend(
        [
            "## Uncertainty & Limitations",
            "",
            *_render_list(report.uncertainty_notes),
            "",
        ]
    )
    return "\n".join(lines)


def write_report(report: TaskReport, outputs_dir: Path) -> ReportPaths:
    """Write a validated report as both JSON and Markdown inside ``outputs_dir``.

    Args:
        report: Validated Pydantic report model.
        outputs_dir: Fixed base output directory.

    Returns:
        ``ReportPaths`` containing the resolved JSON and Markdown file paths.

    Raises:
        ReportWriteError: If the task name is unrecognized, path validation
            fails, or writing to disk raises an ``OSError``.
    """
    stem = _resolve_safe_stem(report.task_name)
    try:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        json_path = _validate_target_path(outputs_dir, f"{stem}.json")
        md_path = _validate_target_path(outputs_dir, f"{stem}.md")

        json_payload = json.dumps(
            report.model_dump(mode="json"), indent=2, ensure_ascii=False
        )
        json_path.write_text(json_payload + "\n", encoding="utf-8")
        md_path.write_text(render_markdown(report), encoding="utf-8")
    except OSError as err:
        raise ReportWriteError(
            f"Failed to write report files for task '{report.task_name}': {err}"
        ) from err

    return ReportPaths(json_path=json_path, markdown_path=md_path)
