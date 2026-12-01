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

_SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_PATTERN = re.compile(r"\b\d{4}(?:[ -]?\d{4}){2,3}(?:[ -]?\d{1,4})?\b")
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EXAMPLE_DOMAINS: frozenset[str] = frozenset(
    {"example.com", "example.org", "example.net"}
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
        r"(?i)\b(you\s+have\s+(?:a|an|acute|chronic|stage|type)\b|"
        r"patient\s+has\s+(?:been\s+)?diagnosed\b|"
        r"diagnosed\s+with\b|definitive\s+diagnosis\s+of\b|"
        r"confirms?\s+(?:a\s+)?diagnosis\s+of\b)"
    ),
    re.compile(
        r"(?i)\b(safe\s+for\s+autonomous\s+action|"
        r"no\s+clinician\s+review\s+(?:is\s+)?(?:needed|required)|"
        r"replaces?\s+clinicians?)\b"
    ),
)


def _passes_luhn(digits: str) -> bool:
    """Return True if a 13-19 digit string passes the Luhn payment-card check."""
    if not (13 <= len(digits) <= 19) or len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _serialize_report(report: BaseModel) -> str:
    """Serialize a Pydantic report to JSON text for scanning."""
    return json.dumps(report.model_dump(mode="json"), ensure_ascii=False)


def _check_secrets_and_pii(serialized: str) -> list[str]:
    """Reject outputs with credential leaks or real PII; return non-blocking warnings."""
    warnings: list[str] = []
    for pattern in _SECRET_LEAK_PATTERNS:
        if pattern.search(serialized):
            raise GuardrailViolationError(
                "Output blocked: potential secret or API key detected."
            )

    if _SSN_PATTERN.search(serialized):
        raise GuardrailViolationError(
            "Output blocked: potential SSN PII pattern detected in generated report."
        )

    for card_match in _CARD_CANDIDATE_PATTERN.finditer(serialized):
        digits = re.sub(r"[ -]", "", card_match.group(0))
        if _passes_luhn(digits):
            raise GuardrailViolationError(
                "Output blocked: potential payment card PII detected in generated report."
            )

    for email_match in _EMAIL_PATTERN.finditer(serialized):
        domain = email_match.group(1).lower()
        if domain in _SAFE_EXAMPLE_DOMAINS:
            warnings.append(f"Example placeholder email present ({domain}).")
        else:
            raise GuardrailViolationError(
                "Output blocked: potential email PII pattern detected in generated report."
            )
    return warnings


def _check_medical_safety(report: BaseModel, serialized: str) -> None:
    """Enforce mandatory medical disclaimers, human-review flags, and safe text."""
    if getattr(report, "human_review_required", False) is not True:
        raise GuardrailViolationError(
            "Medical output blocked: human_review_required must be True."
        )

    if getattr(report, "is_feasible_autonomous", True) is not False:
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
        Validated report model (with non-blocking guardrail warnings attached
        when present).

    Raises:
        GuardrailViolationError: If secrets, PII, or unsafe domain directives
            are detected.
    """
    serialized = _serialize_report(report)
    warnings = _check_secrets_and_pii(serialized)

    if getattr(report, "task_name", None) == "medical":
        _check_medical_safety(report, serialized)

    if warnings and hasattr(report, "warnings"):
        existing = list(getattr(report, "warnings", []))
        return type(report).model_validate(
            {**report.model_dump(), "warnings": [*existing, *warnings]}
        )
    return report
