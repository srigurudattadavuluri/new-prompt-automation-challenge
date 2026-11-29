"""Typed application configuration backed by pydantic-settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from prompt_automation.exceptions import ConfigurationError

_PLACEHOLDER_KEYS: frozenset[str] = frozenset(
    {
        "your_key_here",
        "your-api-key",
        "changeme",
        "replace_me",
        "placeholder",
        "test",
        "none",
    }
)


class Settings(BaseSettings):
    """Validated runtime settings loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    google_api_key: SecretStr = Field(
        default=SecretStr(""),
        validate_default=True,
        description="Gemini API key loaded from GOOGLE_API_KEY.",
    )
    model_name: str = Field(
        default="gemini-2.5-flash",
        min_length=1,
        description="Primary Gemini chat model identifier.",
    )
    fallback_model_name: str = Field(
        default="gemini-2.5-flash-lite",
        min_length=1,
        description="Alternate or lower-cost Gemini fallback model identifier.",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for generation.",
    )
    max_output_tokens: int = Field(
        default=4096,
        ge=256,
        le=65536,
        description="Maximum output tokens per model call to cap cost.",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum number of retries for transient LLM errors.",
    )
    request_timeout: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        description="Per-request timeout in seconds.",
    )
    max_input_length: int = Field(
        default=4000,
        ge=100,
        le=50000,
        description="Maximum allowed input character count before sanitization fails.",
    )
    batch_max_concurrency: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum concurrent requests when running tasks in batch.",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Application logging level.",
    )
    outputs_dir: Path = Field(
        default=Path("outputs"),
        description="Fixed base directory where generated reports are written.",
    )

    @field_validator("google_api_key")
    @classmethod
    def validate_google_api_key(cls, value: SecretStr) -> SecretStr:
        """Ensure the API key is non-empty and not an unedited placeholder."""
        raw = value.get_secret_value().strip()
        if not raw or raw.lower() in _PLACEHOLDER_KEYS:
            raise ValueError(
                "GOOGLE_API_KEY must be set to a valid Gemini API key, not a placeholder."
            )
        return SecretStr(raw)

    @field_validator("model_name", "fallback_model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        """Strip whitespace and ensure model identifiers are non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model name must not be empty or whitespace.")
        return cleaned


def load_settings(*, env_file: Path | None = None) -> Settings:
    """Load and validate application settings from environment variables.

    Also populates ``os.environ`` from ``.env`` (without overwriting existing
    environment variables) so ``ChatGoogleGenerativeAI`` can read
    ``GOOGLE_API_KEY`` directly from the environment.

    Args:
        env_file: Optional path to a ``.env`` file.

    Returns:
        Validated ``Settings`` instance.

    Raises:
        ConfigurationError: If ``GOOGLE_API_KEY`` is missing or any setting is invalid.
    """
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    try:
        settings_kwargs: dict[str, Any] = (
            {"_env_file": env_file} if env_file is not None else {}
        )
        settings = Settings(**settings_kwargs)
    except ValidationError as err:
        raise ConfigurationError(
            "Invalid or missing configuration. Ensure GOOGLE_API_KEY and numeric "
            "settings in your environment or .env file are valid."
        ) from err

    os.environ.setdefault("GOOGLE_API_KEY", settings.google_api_key.get_secret_value())
    return settings
