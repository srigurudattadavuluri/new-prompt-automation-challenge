"""Atomic report serialization and output writer for JSON and Markdown formats.

Restricts filenames to a fixed allowlist using ``pathlib`` and writes via
temporary files + ``os.replace`` so JSON and Markdown pairs are never left
partially written.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from prompt_automation.exceptions import ReportWriteError
from prompt_automation.schemas.common import TaskReport
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.schemas.quantum import CriticalityComparison, QuantumReport

OutputFormat = Literal["both", "json", "markdown"]

_TASK_FILENAMES: dict[str, str] = {
    "ecommerce": "task1_ecommerce",
    "medical": "task2_medical",
    "quantum": "task3_quantum",
}
_SAFE_STEM_RE = re.compile(r"^[a-z0-9_]+$")


@dataclass(frozen=True)
class ReportPaths:
    """Paths to the written JSON and/or Markdown report files."""

    json_path: Path | None
    markdown_path: Path | None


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


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Write text atomically using a same-directory temporary file and rename."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except OSError as err:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise err


def report_exists(
    task_name: str,
    outputs_dir: Path,
    *,
    output_format: OutputFormat = "both",
) -> bool:
    """Return True if all requested output files for ``task_name`` already exist."""
    stem = _resolve_safe_stem(task_name)
    resolved_dir = outputs_dir.resolve()
    if not resolved_dir.exists():
        return False
    checks: list[bool] = []
    if output_format in {"both", "json"}:
        checks.append(_validate_target_path(resolved_dir, f"{stem}.json").exists())
    if output_format in {"both", "markdown"}:
        checks.append(_validate_target_path(resolved_dir, f"{stem}.md").exists())
    return all(checks)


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


def _render_metadata_lines(report: TaskReport) -> list[str]:
    """Render header provenance and performance lines."""
    lines = [
        f"# Task Report: {report.task_name.title()}",
        "",
        f"- **Task:** `{report.task_name}`",
        f"- **Criticality:** `{report.criticality.value}`",
        f"- **Model Used:** `{report.model_used}`",
        f"- **Prompt Version:** `{report.prompt_version}`",
        f"- **Human Review Required:** `{report.human_review_required}`",
    ]
    if report.run_metadata is not None:
        meta = report.run_metadata
        lines.append(f"- **Run ID:** `{meta.run_id}`")
        lines.append(f"- **Generated At:** `{meta.generated_at}`")
        if meta.latency_ms is not None:
            lines.append(f"- **Latency:** `{meta.latency_ms:.2f} ms`")
        if meta.token_usage:
            token_str = ", ".join(
                f"{key}={val}" for key, val in sorted(meta.token_usage.items())
            )
            lines.append(f"- **Token Usage:** `{token_str}`")
        lines.append(f"- **Fallback Used:** `{meta.used_fallback}`")
    lines.extend(["", "## Executive Summary", "", report.summary, ""])
    return lines


def render_markdown(report: TaskReport) -> str:
    """Format any validated TaskReport subclass into a structured Markdown document."""
    lines = _render_metadata_lines(report)

    if isinstance(report, EcommerceReport):
        lines.extend(_render_ecommerce_body(report))
    elif isinstance(report, MedicalReport):
        lines.extend(_render_medical_body(report))
    elif isinstance(report, QuantumReport):
        lines.extend(_render_quantum_body(report))

    if report.warnings:
        lines.extend(["## Guardrail Warnings", "", *_render_list(report.warnings), ""])
    lines.extend(
        [
            "## Uncertainty & Limitations",
            "",
            *_render_list(report.uncertainty_notes),
            "",
        ]
    )
    return "\n".join(lines)


def write_report(
    report: TaskReport,
    outputs_dir: Path,
    *,
    output_format: OutputFormat = "both",
    filename_suffix: str = "",
) -> ReportPaths:
    """Atomically write a validated report as JSON and/or Markdown inside ``outputs_dir``.

    Args:
        report: Validated Pydantic report model.
        outputs_dir: Target output directory.
        output_format: Whether to write ``both``, ``json``, or ``markdown``.
        filename_suffix: Optional safe alphanumeric suffix (used for batch items).

    Returns:
        ``ReportPaths`` containing the written file paths.

    Raises:
        ReportWriteError: If the task name or suffix is unsafe, path validation
            fails, or writing raises an ``OSError``.
    """
    stem = _resolve_safe_stem(report.task_name)
    if filename_suffix:
        if not re.match(r"^_[a-z0-9_]+$", filename_suffix):
            raise ReportWriteError(f"Unsafe filename suffix: {filename_suffix!r}")
        stem = f"{stem}{filename_suffix}"

    json_path: Path | None = None
    md_path: Path | None = None
    try:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        if output_format in {"both", "json"}:
            json_path = _validate_target_path(outputs_dir, f"{stem}.json")
            json_payload = json.dumps(
                report.model_dump(mode="json"), indent=2, ensure_ascii=False
            )
            _atomic_write_text(json_path, json_payload + "\n")
        if output_format in {"both", "markdown"}:
            md_path = _validate_target_path(outputs_dir, f"{stem}.md")
            _atomic_write_text(md_path, render_markdown(report))
    except OSError as err:
        raise ReportWriteError(
            f"Failed to write report files for task '{report.task_name}': {err}"
        ) from err

    return ReportPaths(json_path=json_path, markdown_path=md_path)
