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


def test_guardrails_allow_ordinary_medical_prose_without_false_positive(
    valid_medical_report: MedicalReport,
) -> None:
    """Ordinary prose like 'you have to verify' and 'patient has access' is allowed."""
    prose = valid_medical_report.model_copy(
        update={
            "summary": (
                "Clinicians must ensure you have to verify outputs before each "
                "patient has access to follow-up instructions."
            )
        }
    )
    validated = validate_output(prose)
    assert validated.summary.startswith("Clinicians")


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
        update={"safety_verdict": "The patient has been diagnosed with pneumonia."}
    )
    with pytest.raises(GuardrailViolationError, match="diagnosis"):
        validate_output(unsafe)


def test_guardrails_block_leaked_secret_ssn_and_luhn_card(
    valid_ecommerce_report: EcommerceReport,
) -> None:
    """Secrets, SSNs, real emails, and Luhn-valid payment cards are blocked."""
    with_secret = valid_ecommerce_report.model_copy(
        update={"summary": "Key leaked: AIzaSyDummySecretValue1234567890"}
    )
    with pytest.raises(GuardrailViolationError, match="secret"):
        validate_output(with_secret)

    with_ssn = valid_ecommerce_report.model_copy(
        update={"summary": "Customer record 123-45-6789 included."}
    )
    with pytest.raises(GuardrailViolationError, match="SSN"):
        validate_output(with_ssn)

    with_card = valid_ecommerce_report.model_copy(
        update={"summary": "Test card 4532 0151 1283 0366 leaked."}
    )
    with pytest.raises(GuardrailViolationError, match="payment card"):
        validate_output(with_card)

    with_real_email = valid_ecommerce_report.model_copy(
        update={"summary": "Contact alice.smith@realcorp.io directly."}
    )
    with pytest.raises(GuardrailViolationError, match="email"):
        validate_output(with_real_email)


def test_guardrails_downgrade_example_email_to_warning(
    valid_ecommerce_report: EcommerceReport,
) -> None:
    """RFC-2606 example.com addresses attach a non-blocking warning instead of failing."""
    with_example_email = valid_ecommerce_report.model_copy(
        update={"summary": "Example escalation alias: support@example.com."}
    )
    validated = validate_output(with_example_email)
    assert len(validated.warnings) == 1
    assert "example.com" in validated.warnings[0]
