"""Centralized factory for constructing Gemini chat models from Settings."""

from __future__ import annotations

from langchain_core.caches import InMemoryCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_google_genai import ChatGoogleGenerativeAI

from prompt_automation.config import Settings
from prompt_automation.exceptions import ConfigurationError

_LEGACY_THINKING_BUDGETS: dict[str, int] = {
    "MINIMAL": 0,
    "LOW": 512,
    "MEDIUM": 2048,
    "HIGH": 8192,
}


def configure_llm_cache(*, enabled: bool) -> None:
    """Configure LangChain's in-memory cache once when enabled."""
    if enabled and get_llm_cache() is None:
        set_llm_cache(InMemoryCache())
    elif not enabled and get_llm_cache() is not None:
        set_llm_cache(None)


def create_chat_model(
    settings: Settings,
    *,
    model_name: str | None = None,
    max_output_tokens: int | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ``ChatGoogleGenerativeAI`` client.

    Disables SDK-level retries (``max_retries=0``) so LangChain's bounded
    ``.with_retry()`` wrapper owns retry attempts without double multiplication.
    Reads ``GOOGLE_API_KEY`` from the environment rather than passing secrets in
    code.

    Args:
        settings: Validated application settings.
        model_name: Optional override (used for fallback model creation).
        max_output_tokens: Optional per-task output token cap override.

    Returns:
        Configured ``ChatGoogleGenerativeAI`` instance.

    Raises:
        ConfigurationError: If model name is empty or client creation fails.
    """
    configure_llm_cache(enabled=settings.enable_llm_cache)

    target_model = (model_name or settings.model_name).strip()
    if not target_model:
        raise ConfigurationError("Model name must not be empty.")

    token_limit = (
        max_output_tokens
        if max_output_tokens is not None
        else settings.max_output_tokens
    )
    thinking_kwargs: dict[str, object]
    if "2.5" in target_model:
        thinking_kwargs = {
            "thinking_budget": _LEGACY_THINKING_BUDGETS[settings.thinking_level]
        }
    else:
        thinking_kwargs = {
            "thinking_config": {"thinking_level": settings.thinking_level}
        }

    try:
        return ChatGoogleGenerativeAI(
            model=target_model,
            temperature=settings.temperature,
            max_output_tokens=token_limit,
            timeout=settings.request_timeout,
            max_retries=0,
            **thinking_kwargs,
        )
    except Exception as err:
        raise ConfigurationError(
            f"Failed to initialize ChatGoogleGenerativeAI for model '{target_model}'."
        ) from err
