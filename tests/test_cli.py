"""Tests for CLI entry point, exit codes, and friendly error reporting."""

from __future__ import annotations

import pytest

from prompt_automation import cli
from prompt_automation.config import Settings
from prompt_automation.exceptions import (
    ConfigurationError,
    GuardrailViolationError,
    InputValidationError,
    LLMInvocationError,
    OutputParsingError,
    ReportWriteError,
)
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.schemas.quantum import QuantumReport


def test_cli_runs_single_and_all_tasks_successfully(
    monkeypatch: pytest.MonkeyPatch,
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    valid_medical_report: MedicalReport,
    valid_quantum_report: QuantumReport,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI returns exit code 0 and writes output files for valid runs."""
    monkeypatch.setattr(cli, "load_settings", lambda: sample_settings)
    monkeypatch.setitem(
        cli._TASK_RUNNERS, "ecommerce", lambda text, cfg: valid_ecommerce_report
    )
    monkeypatch.setitem(
        cli._TASK_RUNNERS, "medical", lambda text, cfg: valid_medical_report
    )
    monkeypatch.setitem(
        cli._TASK_RUNNERS, "quantum", lambda text, cfg: valid_quantum_report
    )

    exit_code = cli.main(["--task", "all"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Completed" in captured.out
    assert (sample_settings.outputs_dir / "task1_ecommerce.md").exists()
    assert (sample_settings.outputs_dir / "task2_medical.md").exists()
    assert (sample_settings.outputs_dir / "task3_quantum.md").exists()


@pytest.mark.parametrize(
    ("raised_error", "expected_code"),
    [
        (ConfigurationError("GOOGLE_API_KEY missing"), 2),
        (InputValidationError("prompt-injection detected"), 2),
        (LLMInvocationError("429 rate limit exceeded"), 3),
        (OutputParsingError("schema validation failed"), 4),
        (GuardrailViolationError("unsafe medical dosage"), 4),
        (ReportWriteError("cannot write outputs"), 5),
    ],
)
def test_cli_maps_errors_to_exit_codes_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    sample_settings: Settings,
    capsys: pytest.CaptureFixture[str],
    raised_error: Exception,
    expected_code: int,
) -> None:
    """Expected pipeline failures print clean messages and deterministic exit codes."""
    if isinstance(raised_error, ConfigurationError):

        def _raise_cfg() -> Settings:
            raise raised_error

        monkeypatch.setattr(cli, "load_settings", _raise_cfg)
    else:
        monkeypatch.setattr(cli, "load_settings", lambda: sample_settings)

        def _raise_runner(_text: str | None, _cfg: Settings) -> EcommerceReport:
            raise raised_error

        monkeypatch.setitem(cli._TASK_RUNNERS, "ecommerce", _raise_runner)

    exit_code = cli.main(["--task", "ecommerce"])
    captured = capsys.readouterr()

    assert exit_code == expected_code
    assert "Error" in captured.err
    assert "Traceback (most recent call last)" not in captured.err
