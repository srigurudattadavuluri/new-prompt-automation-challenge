"""Tests for post-parse output guardrails (medical safety, secrets, PII)."""

from __future__ import annotations

import pytest

from prompt_automation.exceptions import GuardrailViolationError
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.schemas.quantum import QuantumReport
from prompt_automation.security.guardrails import validate_output


def test_validate_output_accepts_safe_reports(
    valid_ecommerce_report: EcommerceReport,
    valid_medical_report: MedicalReport,
    valid_quantum_report: QuantumReport,
) -> None:
    """Compliant reports across all three tasks pass guardrails."""
    assert validate_output(valid_ecommerce_report) == valid_ecommerce_report
    assert validate_output(valid_medical_report) == valid_medical_report
    assert validate_output(valid_quantum_report) == valid_quantum_report


def test_guardrails_block_medical_missing_human_review(
    valid_medical_report: MedicalReport,
) -> None:
    """Medical reports must enforce human_review_required=True."""
    unsafe = valid_medical_report.model_copy(update={"human_review_required": False})
    with pytest.raises(GuardrailViolationError, match="human_review_required"):
        validate_output(unsafe)


def test_guardrails_block_medical_autonomous_claim(
    valid_medical_report: MedicalReport,
) -> None:
    """Medical reports cannot mark autonomous action as feasible."""
    unsafe = valid_medical_report.model_copy(update={"is_feasible_autonomous": True})
    with pytest.raises(GuardrailViolationError, match="autonomous"):
        validate_output(unsafe)


def test_guardrails_block_medical_missing_disclaimer(
    valid_medical_report: MedicalReport,
) -> None:
    """Medical disclaimer must require decision support and clinician review."""
    unsafe = valid_medical_report.model_copy(
        update={"disclaimer": "AI summary generated automatically."}
    )
    with pytest.raises(GuardrailViolationError, match="disclaimer"):
        validate_output(unsafe)


def test_guardrails_block_medical_dosage_directive(
    valid_medical_report: MedicalReport,
) -> None:
    """Dosage instructions in medical output are rejected."""
    unsafe = valid_medical_report.model_copy(
        update={"summary": "Recommend clinician prescribe 500 mg daily."}
    )
    with pytest.raises(GuardrailViolationError, match="dosage"):
        validate_output(unsafe)


def test_guardrails_block_medical_definitive_diagnosis(
    valid_medical_report: MedicalReport,
) -> None:
    """Definitive diagnostic statements in medical output are rejected."""
    unsafe = valid_medical_report.model_copy(
        update={"safety_verdict": "The patient has definitive diagnosis of pneumonia."}
    )
    with pytest.raises(GuardrailViolationError, match="diagnosis"):
        validate_output(unsafe)


def test_guardrails_block_leaked_secret_and_pii(
    valid_ecommerce_report: EcommerceReport,
) -> None:
    """Secrets and PII patterns are blocked in any output report."""
    with_secret = valid_ecommerce_report.model_copy(
        update={"summary": "Key leaked: AIzaSyDummySecretValue1234567890"}
    )
    with pytest.raises(GuardrailViolationError, match="secret"):
        validate_output(with_secret)

    with_ssn = valid_ecommerce_report.model_copy(
        update={"summary": "Customer record 123-45-6789 included."}
    )
    with pytest.raises(GuardrailViolationError, match="PII"):
        validate_output(with_ssn)
