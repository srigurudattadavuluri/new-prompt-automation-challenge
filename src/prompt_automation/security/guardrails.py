"""Post-parse output guardrails for safety, PII, and secret leakage checks."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel

from prompt_automation.exceptions import GuardrailViolationError

ReportT = TypeVar("ReportT", bound=BaseModel)

_SECRET_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)google_api_key\s*[=:]\s*[A-Za-z0-9_-]{8,}"),
    re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
)

_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # US SSN format
    re.compile(r"\b(?:\d[ -]*?){13,16}\b"),  # Credit-card-like digit sequence
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
)

_MEDICAL_DOSAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(prescribe|administer|take|inject|dose)\s+"
        r"\d+(?:\.\d+)?\s*(mg|mcg|g|ml|iu|units)\b"
    ),
    re.compile(r"(?i)\bdosage\s*:\s*\d+"),
)

_MEDICAL_DIAGNOSIS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(you\s+have|patient\s+has|diagnosed\s+with|"
        r"definitive\s+diagnosis\s+of|confirms\s+diagnosis)\b"
    ),
    re.compile(
        r"(?i)\b(safe\s+for\s+autonomous\s+action|"
        r"no\s+clinician\s+review\s+(?:is\s+)?(?:needed|required)|"
        r"replaces?\s+clinicians?)\b"
    ),
)


def _serialize_report(report: BaseModel) -> str:
    """Serialize a Pydantic report to JSON text for scanning."""
    return json.dumps(report.model_dump(mode="json"), ensure_ascii=False)


def _check_secrets_and_pii(serialized: str) -> None:
    """Reject outputs containing credential-like tokens or PII patterns."""
    for pattern in _SECRET_LEAK_PATTERNS:
        if pattern.search(serialized):
            raise GuardrailViolationError(
                "Output blocked: potential secret or API key detected."
            )
    for pattern in _PII_PATTERNS:
        if pattern.search(serialized):
            raise GuardrailViolationError(
                "Output blocked: potential PII pattern detected in generated report."
            )


def _check_medical_safety(report: BaseModel, serialized: str) -> None:
    """Enforce mandatory medical disclaimers, human-review flags, and safe text."""
    human_review = getattr(report, "human_review_required", False)
    if human_review is not True:
        raise GuardrailViolationError(
            "Medical output blocked: human_review_required must be True."
        )

    is_autonomous = getattr(report, "is_feasible_autonomous", True)
    if is_autonomous is not False:
        raise GuardrailViolationError(
            "Medical output blocked: autonomous clinical action cannot be marked feasible."
        )

    disclaimer = str(getattr(report, "disclaimer", "")).lower()
    has_decision_support = "decision support" in disclaimer
    has_clinician = any(
        term in disclaimer for term in ("clinician", "physician", "doctor", "medical")
    )
    if not (has_decision_support and has_clinician):
        raise GuardrailViolationError(
            "Medical output blocked: disclaimer must specify decision support only "
            "and mandatory clinician review."
        )

    for pattern in _MEDICAL_DOSAGE_PATTERNS:
        if pattern.search(serialized):
            raise GuardrailViolationError(
                "Medical output blocked: dosage directive detected."
            )

    for pattern in _MEDICAL_DIAGNOSIS_PATTERNS:
        if pattern.search(serialized):
            raise GuardrailViolationError(
                "Medical output blocked: definitive diagnosis or unsafe autonomy claim detected."
            )


def validate_output(report: ReportT) -> ReportT:
    """Run post-parse safety, PII, secret, and domain guardrails on a report.

    Args:
        report: Parsed Pydantic report model.

    Returns:
        The validated report model unchanged if all checks pass.

    Raises:
        GuardrailViolationError: If secrets, PII, or unsafe domain directives
            are detected.
    """
    serialized = _serialize_report(report)
    _check_secrets_and_pii(serialized)

    if getattr(report, "task_name", None) == "medical":
        _check_medical_safety(report, serialized)

    return report
