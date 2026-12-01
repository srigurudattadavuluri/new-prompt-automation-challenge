"""Typed application configuration backed by pydantic-settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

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
        default="gemini-3.5-flash",
        min_length=1,
        description="Primary Gemini chat model identifier.",
    )
    fallback_model_name: str = Field(
        default="gemini-3.5-flash-lite",
        min_length=1,
        description="Alternate or lower-cost Gemini fallback model identifier.",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for generation.",
    )
    thinking_level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"] = Field(
        default="LOW",
        description="Reasoning depth for Gemini 3.x models (trades latency vs depth).",
    )
    max_output_tokens: int = Field(
        default=3072,
        ge=256,
        le=65536,
        description="Default maximum output tokens per model call.",
    )
    ecommerce_max_output_tokens: int = Field(
        default=2048,
        ge=256,
        le=65536,
        description="Per-task token budget for Task 1 (e-commerce).",
    )
    medical_max_output_tokens: int = Field(
        default=2560,
        ge=256,
        le=65536,
        description="Per-task token budget for Task 2 (medical).",
    )
    quantum_max_output_tokens: int = Field(
        default=3584,
        ge=256,
        le=65536,
        description="Per-task token budget for Task 3 (quantum comparison).",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum number of retries for transient LLM errors.",
    )
    max_repair_attempts: int = Field(
        default=1,
        ge=0,
        le=2,
        description="Maximum bounded schema/guardrail repair re-ask attempts.",
    )
    request_timeout: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        description="Per-request timeout in seconds.",
    )
    overall_timeout: float = Field(
        default=75.0,
        gt=0.0,
        le=600.0,
        description="Overall end-to-end wall-clock timeout per task in seconds.",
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
    enable_llm_cache: bool = Field(
        default=True,
        description="Enable LangChain in-memory LLM response caching.",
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

    def max_tokens_for_task(self, task_name: str) -> int:
        """Return the tuned output token cap for a specific task."""
        mapping = {
            "ecommerce": self.ecommerce_max_output_tokens,
            "medical": self.medical_max_output_tokens,
            "quantum": self.quantum_max_output_tokens,
        }
        return mapping.get(task_name, self.max_output_tokens)


def load_settings(*, env_file: Path | None = None) -> Settings:
    """Load and validate application settings without global ``.env`` side effects.

    Reads ``.env`` once via ``pydantic-settings`` and ensures only
    ``GOOGLE_API_KEY`` is visible in ``os.environ`` (without overwriting an
    already-set environment variable) so ``ChatGoogleGenerativeAI`` can read it
    per LangChain recommendations.

    Args:
        env_file: Optional path to a ``.env`` file.

    Returns:
        Validated ``Settings`` instance.

    Raises:
        ConfigurationError: If ``GOOGLE_API_KEY`` is missing or any setting is invalid.
    """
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

    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = settings.google_api_key.get_secret_value()
    return settings
