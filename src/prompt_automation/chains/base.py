"""Shared LCEL chain builder, resilience wrappers, and execution helpers."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Literal, TypeVar, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import LLMResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from prompt_automation.config import Settings
from prompt_automation.exceptions import (
    ConfigurationError,
    LLMInvocationError,
    OutputParsingError,
    PromptAutomationError,
)
from prompt_automation.llm.factory import create_chat_model
from prompt_automation.logging_config import log_task_event
from prompt_automation.schemas.common import TaskReport
from prompt_automation.security.guardrails import validate_output
from prompt_automation.security.sanitizer import sanitize_input
from prompt_automation.utils.retry import is_transient_error

ReportT = TypeVar("ReportT", bound=TaskReport)
TaskName = Literal["ecommerce", "medical", "quantum"]

_SAFETY_FINISH_REASONS: frozenset[str] = frozenset(
    {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
)
_AUTH_ERROR_MARKERS: tuple[str, ...] = (
    "api_key",
    "api key",
    "401",
    "403",
    "permission_denied",
    "unauthenticated",
)

DEFAULT_SCENARIOS: dict[TaskName, str] = {
    "ecommerce": (
        "Assess automating product catalog enrichment, customer support triage, "
        "review summarization, and personalized recommendations for a mid-size "
        "online retailer handling order inquiries and refund requests."
    ),
    "medical": (
        "Assess using AI to assist clinicians with outpatient triage intake, "
        "clinical note drafting, and evidence lookup in a hospital workflow "
        "using synthetic non-identifying examples only."
    ),
    "quantum": (
        "Compare classical AI and current quantum computing for enterprise "
        "automation across low, medium, and high criticality workloads."
    ),
}


class _TokenMetadataCallback(BaseCallbackHandler):
    """Capture token usage metadata from LLM responses without storing prompts."""

    def __init__(self) -> None:
        super().__init__()
        self.token_usage: dict[str, Any] | None = None

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Record token usage metadata if emitted by the model provider."""
        if response.llm_output and "token_usage" in response.llm_output:
            self.token_usage = dict(response.llm_output["token_usage"])
            return
        for gen_list in response.generations:
            for gen in gen_list:
                message = getattr(gen, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if isinstance(usage, dict):
                    self.token_usage = dict(usage)
                    return


def _check_raw_response(raw: Any) -> None:
    """Validate that the raw LLM message is non-empty and not safety-blocked."""
    if raw is None:
        raise LLMInvocationError("LLM returned no response object.")

    metadata = getattr(raw, "response_metadata", {}) or {}
    finish_reason = str(
        metadata.get("finish_reason") or metadata.get("finishReason") or ""
    ).upper()
    if finish_reason in _SAFETY_FINISH_REASONS:
        raise LLMInvocationError(
            f"Model response was blocked by safety filters (reason: {finish_reason})."
        )


def _unwrap_structured_output(payload: Any, schema: type[ReportT]) -> ReportT:
    """Extract and validate the parsed Pydantic report from ``include_raw=True``."""
    if isinstance(payload, schema):
        return payload
    if not isinstance(payload, dict):
        raise OutputParsingError(
            f"Unexpected structured output container type: {type(payload).__name__}."
        )

    raw = payload.get("raw")
    _check_raw_response(raw)

    parsing_error = payload.get("parsing_error")
    if parsing_error is not None:
        cause = parsing_error if isinstance(parsing_error, BaseException) else None
        raise OutputParsingError(
            f"Failed to parse model output into {schema.__name__}: {parsing_error}"
        ) from cause

    parsed = payload.get("parsed")
    if parsed is None:
        if not getattr(raw, "content", None) and not getattr(raw, "tool_calls", None):
            raise LLMInvocationError("Model returned an empty response.")
        raise OutputParsingError(f"Model produced no parsed {schema.__name__} object.")

    if not isinstance(parsed, schema):
        raise OutputParsingError(
            f"Parsed output type mismatch: expected {schema.__name__}, "
            f"got {type(parsed).__name__}."
        )
    return parsed


def _classify_execution_error(err: BaseException) -> PromptAutomationError:
    """Map low-level provider or parsing errors into the custom hierarchy."""
    if isinstance(err, PromptAutomationError):
        return err

    message = str(err).lower()
    if any(marker in message for marker in _AUTH_ERROR_MARKERS):
        return ConfigurationError(
            "Gemini API authentication failed. Verify GOOGLE_API_KEY."
        )
    if is_transient_error(err):
        return LLMInvocationError(f"Transient LLM invocation failure: {err}")
    return LLMInvocationError(f"LLM invocation failed: {err}")


def build_structured_chain(
    prompt: ChatPromptTemplate,
    llm: BaseChatModel,
    schema: type[ReportT],
    *,
    fallback_llm: BaseChatModel | None = None,
    max_retries: int = 2,
    retry_initial_delay: float = 0.25,
    retry_max_delay: float = 2.0,
) -> Runnable[dict[str, Any], ReportT]:
    """Build an LCEL structured-output chain with retries and optional fallback."""
    primary_structured = llm.with_structured_output(
        schema,
        method="json_schema",
        include_raw=True,
    )
    resilient_llm: Runnable[Any, Any] = primary_structured.with_retry(
        retry_if_exception_type=is_transient_error,
        wait_exponential_jitter=True,
        exponential_jitter_params={
            "initial": retry_initial_delay,
            "max": retry_max_delay,
        },
        stop_after_attempt=max(1, max_retries + 1),
    )

    if fallback_llm is not None:
        fallback_structured = fallback_llm.with_structured_output(
            schema,
            method="json_schema",
            include_raw=True,
        )
        resilient_llm = resilient_llm.with_fallbacks([fallback_structured])

    extractor: RunnableLambda[Any, ReportT] = RunnableLambda(
        lambda payload: _unwrap_structured_output(payload, schema)
    )
    return cast(Runnable[dict[str, Any], ReportT], prompt | resilient_llm | extractor)


def _resolve_models(
    settings: Settings,
    llm: BaseChatModel | None,
    fallback_llm: BaseChatModel | None,
) -> tuple[BaseChatModel, BaseChatModel | None]:
    """Return primary and optional fallback models, constructing defaults if needed."""
    primary = llm if llm is not None else create_chat_model(settings)
    if fallback_llm is not None:
        return primary, fallback_llm
    if llm is None and settings.fallback_model_name != settings.model_name:
        return primary, create_chat_model(
            settings, model_name=settings.fallback_model_name
        )
    return primary, None


def _finalize_report(
    report: ReportT,
    *,
    prompt_version: str,
    model_used: str,
) -> ReportT:
    """Attach provenance metadata and enforce post-parse security guardrails."""
    enriched = report.model_copy(
        update={"prompt_version": prompt_version, "model_used": model_used}
    )
    return validate_output(enriched)


def _prepare_chain_and_models(
    *,
    prompt: ChatPromptTemplate,
    schema: type[ReportT],
    settings: Settings,
    llm: BaseChatModel | None,
    fallback_llm: BaseChatModel | None,
) -> tuple[Runnable[dict[str, Any], ReportT], str]:
    """Resolve models, construct the LCEL chain, and return its model name."""
    primary_model, resolved_fallback = _resolve_models(settings, llm, fallback_llm)
    chain = build_structured_chain(
        prompt,
        primary_model,
        schema,
        fallback_llm=resolved_fallback,
        max_retries=settings.max_retries,
    )
    model_name = str(getattr(primary_model, "model", settings.model_name))
    return chain, model_name


def run_task_chain(
    *,
    task_name: TaskName,
    prompt_version: str,
    prompt: ChatPromptTemplate,
    schema: type[ReportT],
    user_input: str,
    settings: Settings,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    logger: logging.Logger | None = None,
) -> ReportT:
    """Sanitize input, invoke an LCEL structured chain, and apply output guardrails."""
    active_logger = logger or logging.getLogger("prompt_automation")
    cleaned_input = sanitize_input(user_input, max_length=settings.max_input_length)
    chain, model_name = _prepare_chain_and_models(
        prompt=prompt,
        schema=schema,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
    )
    callback = _TokenMetadataCallback()
    config = RunnableConfig(
        run_name=f"prompt-automation-{task_name}",
        tags=["prompt-automation", task_name, prompt_version],
        metadata={"task": task_name, "prompt_version": prompt_version},
        callbacks=[callback],
    )

    start = time.perf_counter()
    try:
        report = chain.invoke(
            {"user_input": cleaned_input, "prompt_version": prompt_version},
            config=config,
        )
    except Exception as err:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        log_task_event(
            active_logger,
            "Task execution failed",
            task_name=task_name,
            status="error",
            model_name=model_name,
            latency_ms=elapsed_ms,
            level=logging.ERROR,
        )
        raise _classify_execution_error(err) from err

    validated = _finalize_report(
        report, prompt_version=prompt_version, model_used=model_name
    )
    log_task_event(
        active_logger,
        "Task execution completed",
        task_name=task_name,
        status="ok",
        model_name=validated.model_used,
        latency_ms=(time.perf_counter() - start) * 1000.0,
        token_usage=callback.token_usage,
    )
    return validated


def run_batch(
    *,
    task_name: TaskName,
    prompt_version: str,
    prompt: ChatPromptTemplate,
    schema: type[ReportT],
    user_inputs: Sequence[str],
    settings: Settings,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    logger: logging.Logger | None = None,
) -> list[ReportT]:
    """Run multiple inputs through a task chain using bounded ``.batch()`` concurrency."""
    active_logger = logger or logging.getLogger("prompt_automation")
    cleaned_inputs = [
        {
            "user_input": sanitize_input(item, max_length=settings.max_input_length),
            "prompt_version": prompt_version,
        }
        for item in user_inputs
    ]
    chain, model_name = _prepare_chain_and_models(
        prompt=prompt,
        schema=schema,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
    )
    config = RunnableConfig(
        run_name=f"prompt-automation-{task_name}-batch",
        tags=["prompt-automation", task_name, "batch"],
        metadata={"task": task_name, "prompt_version": prompt_version},
        max_concurrency=settings.batch_max_concurrency,
    )

    start = time.perf_counter()
    try:
        results = chain.batch(cleaned_inputs, config=config)
    except Exception as err:
        log_task_event(
            active_logger,
            "Batch execution failed",
            task_name=task_name,
            status="error",
            model_name=model_name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            level=logging.ERROR,
        )
        raise _classify_execution_error(err) from err

    validated = [
        _finalize_report(item, prompt_version=prompt_version, model_used=model_name)
        for item in results
    ]
    log_task_event(
        active_logger,
        "Batch execution completed",
        task_name=task_name,
        status="ok",
        model_name=model_name,
        latency_ms=(time.perf_counter() - start) * 1000.0,
    )
    return validated
