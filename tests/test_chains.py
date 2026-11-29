"""Tests for LCEL task chains, schema constraints, batching, and report writing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from prompt_automation.chains import run_batch, run_ecommerce, run_medical, run_quantum
from prompt_automation.config import Settings
from prompt_automation.exceptions import ReportWriteError
from prompt_automation.prompts.ecommerce import ECOMMERCE_PROMPT_V1
from prompt_automation.prompts.medical import MEDICAL_PROMPT_V1
from prompt_automation.prompts.quantum import QUANTUM_PROMPT_V1
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.schemas.quantum import QuantumReport
from prompt_automation.services.report_writer import write_report
from tests.conftest import FakeStructuredChatModel


def test_ecommerce_chain_parses_valid_response(
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """E-commerce chain executes LCEL pipeline and returns validated EcommerceReport."""
    fake_llm = fake_model_factory([valid_ecommerce_report], model="gemini-fake-ecom")
    result = run_ecommerce(
        "Evaluate store support automation", sample_settings, llm=fake_llm
    )

    assert isinstance(result, EcommerceReport)
    assert result.is_feasible is True
    assert result.prompt_version == ECOMMERCE_PROMPT_V1
    assert result.model_used == "gemini-fake-ecom"


def test_medical_chain_parses_valid_response(
    sample_settings: Settings,
    valid_medical_report: MedicalReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Medical chain returns validated MedicalReport with 5 pros and 5 cons."""
    fake_llm = fake_model_factory([valid_medical_report], model="gemini-fake-med")
    result = run_medical(
        "Evaluate outpatient triage support", sample_settings, llm=fake_llm
    )

    assert isinstance(result, MedicalReport)
    assert len(result.pros) == 5
    assert len(result.cons) == 5
    assert result.human_review_required is True
    assert result.is_feasible_autonomous is False
    assert result.prompt_version == MEDICAL_PROMPT_V1


def test_quantum_chain_parses_valid_response(
    sample_settings: Settings,
    valid_quantum_report: QuantumReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Quantum chain returns validated QuantumReport with 5 comparisons per tier."""
    fake_llm = fake_model_factory([valid_quantum_report], model="gemini-fake-q")
    result = run_quantum(None, sample_settings, llm=fake_llm)

    assert isinstance(result, QuantumReport)
    assert len(result.low_criticality.comparisons) == 5
    assert len(result.medium_criticality.comparisons) == 5
    assert len(result.high_criticality.comparisons) == 5
    assert result.prompt_version == QUANTUM_PROMPT_V1


def test_schema_rejects_wrong_item_counts(
    valid_medical_report: MedicalReport,
    valid_quantum_report: QuantumReport,
) -> None:
    """Schemas enforce exact 5-bullet constraints for medical and quantum reports."""
    med_data = valid_medical_report.model_dump()
    med_data["pros"] = med_data["pros"][:4]
    with pytest.raises(ValidationError):
        MedicalReport.model_validate(med_data)

    q_data = valid_quantum_report.model_dump()
    q_data["high_criticality"]["comparisons"] = q_data["high_criticality"][
        "comparisons"
    ][:4]
    with pytest.raises(ValidationError):
        QuantumReport.model_validate(q_data)


def test_schema_rejects_empty_strings(valid_ecommerce_report: EcommerceReport) -> None:
    """Whitespace-only fields or list entries fail Pydantic validation."""
    data = valid_ecommerce_report.model_dump()
    data["summary"] = "   "
    with pytest.raises(ValidationError):
        EcommerceReport.model_validate(data)

    data_valid = valid_ecommerce_report.model_dump()
    data_valid["use_cases"][0] = "  "
    with pytest.raises(ValidationError):
        EcommerceReport.model_validate(data_valid)


def test_run_batch_executes_with_concurrency(
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """run_batch processes multiple scenarios using bounded LCEL .batch()."""
    from prompt_automation.prompts.ecommerce import ECOMMERCE_PROMPT

    fake_llm = fake_model_factory([valid_ecommerce_report, valid_ecommerce_report])
    results = run_batch(
        task_name="ecommerce",
        prompt_version=ECOMMERCE_PROMPT_V1,
        prompt=ECOMMERCE_PROMPT,
        schema=EcommerceReport,
        user_inputs=["Scenario one", "Scenario two"],
        settings=sample_settings,
        llm=fake_llm,
    )
    assert len(results) == 2
    assert all(isinstance(item, EcommerceReport) for item in results)


def test_report_writer_writes_json_and_markdown(
    tmp_path: Path,
    valid_ecommerce_report: EcommerceReport,
    valid_medical_report: MedicalReport,
    valid_quantum_report: QuantumReport,
) -> None:
    """write_report outputs valid JSON and Markdown inside the fixed outputs directory."""
    out_dir = tmp_path / "outputs"
    for report in (valid_ecommerce_report, valid_medical_report, valid_quantum_report):
        paths = write_report(report, out_dir)
        assert paths.json_path.exists()
        assert paths.markdown_path.exists()
        assert paths.json_path.parent == out_dir.resolve()


def test_report_writer_rejects_unsafe_task_and_io_errors(
    tmp_path: Path,
    valid_ecommerce_report: EcommerceReport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """write_report rejects unknown task names and wraps OSErrors as ReportWriteError."""
    bad_report = valid_ecommerce_report.model_copy(update={"task_name": "../escape"})
    with pytest.raises(ReportWriteError, match="Unsupported"):
        write_report(bad_report, tmp_path)

    def _fail_write(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", _fail_write)
    with pytest.raises(ReportWriteError, match="disk full"):
        write_report(valid_ecommerce_report, tmp_path)
