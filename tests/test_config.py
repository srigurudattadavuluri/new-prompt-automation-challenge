"""Tests for configuration loading, validation, caching, and secret masking."""

from __future__ import annotations

import logging
import os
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
    empty_env.write_text("MODEL_NAME=gemini-3.5-flash\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY"):
        load_settings(env_file=empty_env)


def test_load_settings_does_not_leak_unrelated_env_vars_globally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """pydantic-settings reads .env without exporting unrelated keys into os.environ."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("UNRELATED_ENV_SETTING", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GOOGLE_API_KEY=valid-isolated-key\nUNRELATED_ENV_SETTING=should_not_export\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file)
    assert settings.google_api_key.get_secret_value() == "valid-isolated-key"
    assert "UNRELATED_ENV_SETTING" not in os.environ
    assert os.environ.get("GOOGLE_API_KEY") == "valid-isolated-key"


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


def test_create_chat_model_disables_client_retries_and_sets_thinking_config(
    monkeypatch: pytest.MonkeyPatch, sample_settings: Settings
) -> None:
    """Factory sets max_retries=0 and uses thinking_config for Gemini 3.x models."""
    captured: dict[str, object] = {}

    class _DummyChatModel:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(
        "prompt_automation.llm.factory.ChatGoogleGenerativeAI", _DummyChatModel
    )

    create_chat_model(
        sample_settings, model_name="gemini-3.5-flash-lite", max_output_tokens=1500
    )
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert captured["max_retries"] == 0
    assert captured["max_output_tokens"] == 1500
    assert captured["thinking_config"] == {"thinking_level": "LOW"}
    assert "google_api_key" not in captured

    captured.clear()
    create_chat_model(sample_settings, model_name="gemini-2.5-flash")
    assert captured["thinking_budget"] == 512

    def _fail_init(**_kwargs: object) -> object:
        raise RuntimeError("client init error")

    monkeypatch.setattr(
        "prompt_automation.llm.factory.ChatGoogleGenerativeAI", _fail_init
    )
    with pytest.raises(ConfigurationError, match="Failed to initialize"):
        create_chat_model(sample_settings)
