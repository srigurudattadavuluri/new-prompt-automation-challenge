"""Tests for retries, fallbacks, timeouts, rate limits, malformed output, and safety blocks."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from langchain_core.messages import AIMessage

from prompt_automation.chains.base import build_structured_chain, run_task_chain
from prompt_automation.config import Settings
from prompt_automation.exceptions import (
    ConfigurationError,
    LLMInvocationError,
    OutputParsingError,
)
from prompt_automation.prompts.ecommerce import ECOMMERCE_PROMPT, ECOMMERCE_PROMPT_V1
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.utils.retry import compute_backoff_delay, is_transient_error
from tests.conftest import FakeStructuredChatModel


def test_transient_retry_recovers_on_timeout_and_rate_limit(
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Chain retries transient TimeoutError and 429 rate limits and succeeds."""
    primary = fake_model_factory(
        [
            TimeoutError("Request timed out"),
            RuntimeError("429 Resource Exhausted: rate limit"),
            valid_ecommerce_report,
        ]
    )
    chain = build_structured_chain(
        ECOMMERCE_PROMPT,
        primary,
        EcommerceReport,
        max_retries=2,
        retry_initial_delay=0.01,
        retry_max_delay=0.02,
    )
    result = chain.invoke(
        {"user_input": "Check checkout triage", "prompt_version": ECOMMERCE_PROMPT_V1}
    )
    assert isinstance(result, EcommerceReport)
    assert primary.call_count == 3


def test_fallback_model_triggered_when_primary_exhausted(
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Fallback model is invoked when primary fails all retry attempts."""
    primary = fake_model_factory(
        [
            ConnectionError("network unreachable"),
            ConnectionError("network unreachable"),
            ConnectionError("network unreachable"),
        ],
        model="gemini-primary",
    )
    fallback = fake_model_factory([valid_ecommerce_report], model="gemini-fallback")

    result = run_task_chain(
        task_name="ecommerce",
        prompt_version=ECOMMERCE_PROMPT_V1,
        prompt=ECOMMERCE_PROMPT,
        schema=EcommerceReport,
        user_input="Evaluate product descriptions",
        settings=sample_settings,
        llm=primary,
        fallback_llm=fallback,
    )
    assert isinstance(result, EcommerceReport)
    assert primary.call_count == 3
    assert fallback.call_count == 1


def test_exhausted_primary_and_fallback_raises_llm_invocation_error(
    sample_settings: Settings,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Persistent network or rate-limit errors raise LLMInvocationError."""
    primary = fake_model_factory([TimeoutError("timeout")] * 4)
    fallback = fake_model_factory([RuntimeError("429 rate limit")])

    with pytest.raises(LLMInvocationError):
        run_task_chain(
            task_name="ecommerce",
            prompt_version=ECOMMERCE_PROMPT_V1,
            prompt=ECOMMERCE_PROMPT,
            schema=EcommerceReport,
            user_input="Evaluate support triage",
            settings=sample_settings,
            llm=primary,
            fallback_llm=fallback,
        )


def test_malformed_json_raises_output_parsing_error_without_retry(
    sample_settings: Settings,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Malformed JSON or schema errors raise OutputParsingError without wasting retries."""
    malformed_payload = {
        "raw": AIMessage(content="{invalid json"),
        "parsed": None,
        "parsing_error": ValueError("Invalid JSON from model"),
    }
    primary = fake_model_factory([malformed_payload])

    with pytest.raises(OutputParsingError, match="Failed to parse"):
        run_task_chain(
            task_name="ecommerce",
            prompt_version=ECOMMERCE_PROMPT_V1,
            prompt=ECOMMERCE_PROMPT,
            schema=EcommerceReport,
            user_input="Evaluate catalog automation",
            settings=sample_settings,
            llm=primary,
        )
    assert primary.call_count == 1


def test_safety_blocked_and_empty_responses_raise_llm_invocation_error(
    sample_settings: Settings,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Safety-filtered or empty Gemini responses raise LLMInvocationError."""
    safety_blocked = {
        "raw": AIMessage(content="", response_metadata={"finish_reason": "SAFETY"}),
        "parsed": None,
        "parsing_error": None,
    }
    primary = fake_model_factory([safety_blocked])
    with pytest.raises(LLMInvocationError, match="safety filters"):
        run_task_chain(
            task_name="ecommerce",
            prompt_version=ECOMMERCE_PROMPT_V1,
            prompt=ECOMMERCE_PROMPT,
            schema=EcommerceReport,
            user_input="Evaluate catalog automation",
            settings=sample_settings,
            llm=primary,
        )

    empty_response = {
        "raw": AIMessage(content=""),
        "parsed": None,
        "parsing_error": None,
    }
    primary_empty = fake_model_factory([empty_response])
    with pytest.raises(LLMInvocationError, match="empty response"):
        run_task_chain(
            task_name="ecommerce",
            prompt_version=ECOMMERCE_PROMPT_V1,
            prompt=ECOMMERCE_PROMPT,
            schema=EcommerceReport,
            user_input="Evaluate catalog automation",
            settings=sample_settings,
            llm=primary_empty,
        )


def test_auth_error_maps_to_configuration_error_without_retry(
    sample_settings: Settings,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """401/API_KEY failures map to ConfigurationError and do not retry."""
    primary = fake_model_factory([RuntimeError("401 UNAUTHENTICATED: invalid API_KEY")])
    with pytest.raises(ConfigurationError, match="authentication"):
        run_task_chain(
            task_name="ecommerce",
            prompt_version=ECOMMERCE_PROMPT_V1,
            prompt=ECOMMERCE_PROMPT,
            schema=EcommerceReport,
            user_input="Evaluate catalog automation",
            settings=sample_settings,
            llm=primary,
        )
    assert primary.call_count == 1


def test_retry_utility_helpers() -> None:
    """is_transient_error distinguishes transient vs auth errors and backoff stays bounded."""
    assert is_transient_error(TimeoutError("t")) is True
    assert is_transient_error(RuntimeError("HTTP 429 quota exceeded")) is True
    assert is_transient_error(RuntimeError("401 invalid api_key")) is False
    assert is_transient_error(ValueError("validation error")) is False

    delay = compute_backoff_delay(2, base_seconds=0.5, max_seconds=4.0)
    assert 1.0 <= delay <= 2.0
