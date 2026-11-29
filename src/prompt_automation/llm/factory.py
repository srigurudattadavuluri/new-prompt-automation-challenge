"""Centralized factory for constructing Gemini chat models from Settings."""

from __future__ import annotations

import os

from langchain_google_genai import ChatGoogleGenerativeAI

from prompt_automation.config import Settings
from prompt_automation.exceptions import ConfigurationError


def create_chat_model(
    settings: Settings,
    *,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ``ChatGoogleGenerativeAI`` client.

    Reads ``GOOGLE_API_KEY`` from the environment as recommended by LangChain
    documentation rather than passing raw secret values directly in code.

    Args:
        settings: Validated application settings.
        model_name: Optional override (used for fallback model creation).

    Returns:
        Configured ``ChatGoogleGenerativeAI`` instance.

    Raises:
        ConfigurationError: If ``GOOGLE_API_KEY`` is missing or client
            initialization fails.
    """
    if not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = settings.google_api_key.get_secret_value()

    target_model = (model_name or settings.model_name).strip()
    if not target_model:
        raise ConfigurationError("Model name must not be empty.")

    try:
        return ChatGoogleGenerativeAI(
            model=target_model,
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
            timeout=settings.request_timeout,
            max_retries=settings.max_retries,
        )
    except Exception as err:
        raise ConfigurationError(
            f"Failed to initialize ChatGoogleGenerativeAI for model '{target_model}'."
        ) from err
