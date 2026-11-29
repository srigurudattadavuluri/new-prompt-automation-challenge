"""Tests for configuration loading, validation, and secret masking."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from prompt_automation.config import Settings, load_settings
from prompt_automation.exceptions import ConfigurationError
from prompt_automation.llm.factory import create_chat_model
from prompt_automation.logging_config import (
    SecretRedactingFilter,
    configure_logging,
    log_task_event,
)


def test_load_settings_missing_api_key_fails_fast(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing GOOGLE_API_KEY raises ConfigurationError."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("MODEL_NAME=gemini-2.5-flash\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY"):
        load_settings(env_file=empty_env)


@pytest.mark.parametrize("bad_key", ["", "   ", "your_key_here", "CHANGEME"])
def test_load_settings_rejects_placeholder_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_key: str
) -> None:
    """Placeholder or blank API keys are rejected."""
    monkeypatch.setenv("GOOGLE_API_KEY", bad_key)
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_settings(env_file=env_file)


def test_load_settings_rejects_invalid_numeric_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Out-of-bounds temperature or retries raise ConfigurationError."""
    monkeypatch.setenv("GOOGLE_API_KEY", "valid-test-key-value")
    monkeypatch.setenv("TEMPERATURE", "9.5")
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_settings(env_file=env_file)


def test_secret_str_masks_api_key_in_repr_and_str(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SecretStr hides the raw key in str() and repr()."""
    secret_val = "AIzaTestDummySecret1234567890"
    monkeypatch.setenv("GOOGLE_API_KEY", secret_val)
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")

    settings = load_settings(env_file=env_file)
    assert secret_val not in str(settings)
    assert secret_val not in repr(settings)
    assert "**********" in repr(settings)


def test_logging_filter_redacts_api_keys(caplog: pytest.LogCaptureFixture) -> None:
    """SecretRedactingFilter masks credential substrings before logging."""
    logger = configure_logging("INFO")
    record = logging.LogRecord(
        name="prompt_automation",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Attempted call with key AIzaDummySecretValue1234567890",
        args=(),
        exc_info=None,
    )
    SecretRedactingFilter().filter(record)
    assert "AIzaDummySecretValue1234567890" not in str(record.msg)
    assert "[REDACTED]" in str(record.msg)

    with caplog.at_level(logging.INFO, logger="prompt_automation"):
        log_task_event(logger, "Task metadata", task_name="ecommerce", latency_ms=12.34)


def test_create_chat_model_uses_settings_and_handles_init_failure(
    monkeypatch: pytest.MonkeyPatch, sample_settings: Settings
) -> None:
    """Factory passes Settings fields without passing the raw API key as code literal."""
    captured: dict[str, object] = {}

    class _DummyChatModel:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(
        "prompt_automation.llm.factory.ChatGoogleGenerativeAI", _DummyChatModel
    )
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    create_chat_model(sample_settings, model_name="gemini-2.5-flash-lite")
    assert captured["model"] == "gemini-2.5-flash-lite"
    assert captured["temperature"] == sample_settings.temperature
    assert captured["max_output_tokens"] == sample_settings.max_output_tokens
    assert "google_api_key" not in captured

    def _fail_init(**_kwargs: object) -> object:
        raise RuntimeError("client init error")

    monkeypatch.setattr(
        "prompt_automation.llm.factory.ChatGoogleGenerativeAI", _fail_init
    )
    with pytest.raises(ConfigurationError, match="Failed to initialize"):
        create_chat_model(sample_settings)
