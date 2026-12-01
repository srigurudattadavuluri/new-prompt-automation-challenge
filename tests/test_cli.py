"""Tests for CLI options, async concurrency, batch mode, and error exit codes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from prompt_automation import cli
from prompt_automation.chains.base import BatchFailure, BatchResult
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


def test_cli_runs_all_tasks_concurrently_and_skips_existing(
    monkeypatch: pytest.MonkeyPatch,
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    valid_medical_report: MedicalReport,
    valid_quantum_report: QuantumReport,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI runs all tasks concurrently and honors --skip-existing on rerun."""
    monkeypatch.setattr(cli, "load_settings", lambda: sample_settings)

    async def _ecom(_text: str | None, _cfg: Settings) -> EcommerceReport:
        await asyncio.sleep(0.02)
        return valid_ecommerce_report

    async def _med(_text: str | None, _cfg: Settings) -> MedicalReport:
        await asyncio.sleep(0.02)
        return valid_medical_report

    async def _quant(_text: str | None, _cfg: Settings) -> QuantumReport:
        await asyncio.sleep(0.02)
        return valid_quantum_report

    monkeypatch.setitem(cli._TASK_RUNNERS, "ecommerce", _ecom)
    monkeypatch.setitem(cli._TASK_RUNNERS, "medical", _med)
    monkeypatch.setitem(cli._TASK_RUNNERS, "quantum", _quant)

    exit_code = cli.main(["--task", "all"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Completed" in captured.out
    assert (sample_settings.outputs_dir / "task1_ecommerce.md").exists()
    assert (sample_settings.outputs_dir / "task2_medical.md").exists()
    assert (sample_settings.outputs_dir / "task3_quantum.md").exists()

    skip_exit = cli.main(["--task", "all", "--skip-existing"])
    skip_out = capsys.readouterr()
    assert skip_exit == 0
    assert "Skipped" in skip_out.out


def test_cli_mid_run_failure_does_not_abort_other_tasks(
    monkeypatch: pytest.MonkeyPatch,
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    valid_quantum_report: QuantumReport,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When one task fails during --task all, remaining tasks still succeed and write."""
    monkeypatch.setattr(cli, "load_settings", lambda: sample_settings)

    async def _ecom(_text: str | None, _cfg: Settings) -> EcommerceReport:
        return valid_ecommerce_report

    async def _med(_text: str | None, _cfg: Settings) -> MedicalReport:
        raise LLMInvocationError("medical model timeout")

    async def _quant(_text: str | None, _cfg: Settings) -> QuantumReport:
        return valid_quantum_report

    monkeypatch.setitem(cli._TASK_RUNNERS, "ecommerce", _ecom)
    monkeypatch.setitem(cli._TASK_RUNNERS, "medical", _med)
    monkeypatch.setitem(cli._TASK_RUNNERS, "quantum", _quant)

    exit_code = cli.main(["--task", "all"])
    captured = capsys.readouterr()

    assert exit_code == 3
    assert (sample_settings.outputs_dir / "task1_ecommerce.md").exists()
    assert not (sample_settings.outputs_dir / "task2_medical.md").exists()
    assert (sample_settings.outputs_dir / "task3_quantum.md").exists()
    assert "medical" in captured.err


def test_cli_input_file_batch_mode_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --input-file runs batch mode and honors --output-dir, --format, --model."""
    monkeypatch.setattr(cli, "load_settings", lambda: sample_settings)
    batch_file = tmp_path / "scenarios.txt"
    batch_file.write_text("Scenario A\nScenario B\n", encoding="utf-8")
    custom_out = tmp_path / "custom_reports"

    async def _batch_ecom(
        scenarios: list[str], cfg: Settings
    ) -> BatchResult[EcommerceReport]:
        assert scenarios == ["Scenario A", "Scenario B"]
        assert cfg.model_name == "gemini-3.5-flash-lite"
        return BatchResult(
            succeeded=[valid_ecommerce_report],
            failed=[
                BatchFailure(index=1, error_type="InputValidationError", message="bad")
            ],
        )

    monkeypatch.setitem(cli._BATCH_RUNNERS, "ecommerce", _batch_ecom)

    exit_code = cli.main(
        [
            "--task",
            "ecommerce",
            "--input-file",
            str(batch_file),
            "--output-dir",
            str(custom_out),
            "--format",
            "json",
            "--model",
            "gemini-3.5-flash-lite",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 5
    assert (custom_out / "task1_ecommerce_batch_1.json").exists()
    assert not (custom_out / "task1_ecommerce_batch_1.md").exists()
    assert "Batch item #2 failed" in captured.err


def test_cli_rejects_input_with_task_all(capsys: pytest.CaptureFixture[str]) -> None:
    """Passing --input with --task all fails cleanly with InputValidationError."""
    exit_code = cli.main(["--task", "all", "--input", "Only for one domain"])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "InputValidationError" in captured.err


@pytest.mark.parametrize(
    ("raised_error", "expected_code"),
    [
        (ConfigurationError("GOOGLE_API_KEY missing"), 2),
        (InputValidationError("prompt-injection detected"), 2),
        (LLMInvocationError("429 rate limit exceeded"), 3),
        (OutputParsingError("schema validation failed"), 4),
        (GuardrailViolationError("unsafe medical dosage"), 4),
        (ReportWriteError("cannot write outputs"), 5),
        (RuntimeError("unexpected crash"), 1),
    ],
)
def test_cli_maps_errors_to_exit_codes_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    sample_settings: Settings,
    capsys: pytest.CaptureFixture[str],
    raised_error: Exception,
    expected_code: int,
) -> None:
    """Expected and unexpected failures print clean messages without raw tracebacks."""
    if isinstance(raised_error, ConfigurationError):

        def _raise_cfg() -> Settings:
            raise raised_error

        monkeypatch.setattr(cli, "load_settings", _raise_cfg)
    else:
        monkeypatch.setattr(cli, "load_settings", lambda: sample_settings)

        async def _raise_runner(_text: str | None, _cfg: Settings) -> EcommerceReport:
            raise raised_error

        monkeypatch.setitem(cli._TASK_RUNNERS, "ecommerce", _raise_runner)

    exit_code = cli.main(["--task", "ecommerce"])
    captured = capsys.readouterr()

    assert exit_code == expected_code
    assert "Error" in captured.err
    assert "Traceback (most recent call last)" not in captured.err
