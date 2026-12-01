"""Tests for typed SDK error classification, retries, fallbacks, provenance, and repair."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

import httpx
import pytest
from google.genai import errors as genai_errors
from langchain_core.messages import AIMessage

from prompt_automation.chains.base import (
    arun_task_chain,
    build_structured_chain,
    run_task_chain,
)
from prompt_automation.config import Settings
from prompt_automation.exceptions import (
    ConfigurationError,
    LLMInvocationError,
    OutputParsingError,
)
from prompt_automation.prompts.ecommerce import ECOMMERCE_PROMPT, ECOMMERCE_PROMPT_V1
from prompt_automation.prompts.medical import MEDICAL_PROMPT, MEDICAL_PROMPT_V1
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.utils.retry import (
    classify_provider_error,
    compute_backoff_delay,
    is_transient_error,
)
from tests.conftest import FakeStructuredChatModel


def test_transient_retry_recovers_and_accumulates_token_usage(
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Chain retries transient errors, succeeds, and sums tokens across attempts."""
    primary = fake_model_factory(
        [
            TimeoutError("Request timed out"),
            genai_errors.ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Rate limit",
                    }
                },
            ),
            valid_ecommerce_report,
        ],
        model="gemini-3.5-flash",
    )
    result = run_task_chain(
        task_name="ecommerce",
        prompt_version=ECOMMERCE_PROMPT_V1,
        prompt=ECOMMERCE_PROMPT,
        schema=EcommerceReport,
        user_input="Check checkout triage",
        settings=sample_settings,
        llm=primary,
    )
    assert isinstance(result, EcommerceReport)
    assert primary.call_count == 3
    assert result.run_metadata is not None
    assert result.run_metadata.token_usage["total_tokens"] == 360


def test_fallback_provenance_records_actual_model_and_logs_fallback(
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When fallback answers, model_used and run_metadata.used_fallback reflect it accurately."""
    primary = fake_model_factory(
        [
            ConnectionError("network unreachable"),
            ConnectionError("network unreachable"),
            ConnectionError("network unreachable"),
        ],
        model="gemini-3.5-flash",
    )
    fallback = fake_model_factory(
        [valid_ecommerce_report], model="gemini-3.5-flash-lite"
    )

    with caplog.at_level(logging.INFO, logger="prompt_automation"):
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

    assert result.model_used == "gemini-3.5-flash-lite"
    assert result.run_metadata is not None
    assert result.run_metadata.used_fallback is True
    assert primary.call_count == 3
    assert fallback.call_count == 1
    assert any(
        getattr(rec, "metadata", {}).get("status") == "fallback"
        for rec in caplog.records
    )


def test_bounded_repair_recovers_from_schema_and_guardrail_failures(
    sample_settings: Settings,
    valid_medical_report: MedicalReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Bounded repair re-ask fixes a schema parse error and accumulates tokens."""
    malformed_once = {
        "raw": AIMessage(
            content="{bad",
            response_metadata={"model_name": "gemini-3.5-flash"},
            usage_metadata={
                "input_tokens": 50,
                "output_tokens": 20,
                "total_tokens": 70,
            },
        ),
        "parsed": None,
        "parsing_error": ValueError(
            "List should have at least 5 items after validation"
        ),
    }
    primary = fake_model_factory(
        [malformed_once, valid_medical_report], model="gemini-3.5-flash"
    )

    result = run_task_chain(
        task_name="medical",
        prompt_version=MEDICAL_PROMPT_V1,
        prompt=MEDICAL_PROMPT,
        schema=MedicalReport,
        user_input="Evaluate triage documentation",
        settings=sample_settings,
        llm=primary,
    )
    assert isinstance(result, MedicalReport)
    assert primary.call_count == 2
    assert result.run_metadata is not None
    assert result.run_metadata.token_usage["total_tokens"] == 430


def test_malformed_json_with_zero_repairs_raises_output_parsing_error(
    sample_settings: Settings,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """When repair budget is exhausted, malformed output raises OutputParsingError."""
    no_repair_settings = sample_settings.model_copy(update={"max_repair_attempts": 0})
    malformed = {
        "raw": AIMessage(content="{invalid json"),
        "parsed": None,
        "parsing_error": ValueError("Invalid JSON from model"),
    }
    primary = fake_model_factory([malformed])

    with pytest.raises(OutputParsingError, match="Failed to parse"):
        run_task_chain(
            task_name="ecommerce",
            prompt_version=ECOMMERCE_PROMPT_V1,
            prompt=ECOMMERCE_PROMPT,
            schema=EcommerceReport,
            user_input="Evaluate catalog automation",
            settings=no_repair_settings,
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


def test_typed_sdk_error_classification_avoids_substring_false_positives(
    sample_settings: Settings,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """SDK status codes, daily quota, and token-count messages classify accurately."""
    auth_err = genai_errors.ClientError(
        401, {"error": {"code": 401, "status": "UNAUTHENTICATED", "message": "Bad key"}}
    )
    assert classify_provider_error(auth_err) == (False, "auth")

    daily_quota_err = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Exceeded your current quota per day",
            }
        },
    )
    assert classify_provider_error(daily_quota_err) == (False, "daily_quota")

    rpm_err = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Rate limit",
            }
        },
    )
    assert classify_provider_error(rpm_err) == (True, "rate_limit")

    assert classify_provider_error(httpx.ReadTimeout("timed out")) == (
        True,
        "transient",
    )
    assert classify_provider_error(RuntimeError("Prompt used 4012 tokens")) == (
        False,
        "unknown",
    )

    primary = fake_model_factory([auth_err])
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


def test_async_overall_timeout_raises_llm_invocation_error(
    sample_settings: Settings,
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """Overall wall-clock timeout stops slow calls cleanly with LLMInvocationError."""
    tight_settings = sample_settings.model_copy(update={"overall_timeout": 0.05})
    slow_llm = fake_model_factory([valid_ecommerce_report], delay_seconds=0.3)

    with pytest.raises(LLMInvocationError, match="timed out"):
        asyncio.run(
            arun_task_chain(
                task_name="ecommerce",
                prompt_version=ECOMMERCE_PROMPT_V1,
                prompt=ECOMMERCE_PROMPT,
                schema=EcommerceReport,
                user_input="Evaluate catalog automation",
                settings=tight_settings,
                llm=slow_llm,
            )
        )


def test_retry_utility_helpers() -> None:
    """is_transient_error and compute_backoff_delay behave within bounds."""
    assert is_transient_error(TimeoutError("t")) is True
    assert is_transient_error(RuntimeError("HTTP 429 rate limit")) is True
    assert is_transient_error(RuntimeError("401 invalid api_key")) is False

    delay = compute_backoff_delay(2, base_seconds=0.5, max_seconds=4.0)
    assert 1.0 <= delay <= 2.0


def test_build_structured_chain_retry_smoke(
    valid_ecommerce_report: EcommerceReport,
    fake_model_factory: Callable[..., FakeStructuredChatModel],
) -> None:
    """build_structured_chain composes LCEL prompt, retries, and unwrap cleanly."""
    model = fake_model_factory([TimeoutError("t"), valid_ecommerce_report])
    chain = build_structured_chain(
        ECOMMERCE_PROMPT,
        model,
        EcommerceReport,
        max_retries=1,
        retry_initial_delay=0.01,
        retry_max_delay=0.02,
    )
    report, _, _ = chain.invoke(
        {"user_input": "Check recommendations", "prompt_version": ECOMMERCE_PROMPT_V1}
    )
    assert isinstance(report, EcommerceReport)
