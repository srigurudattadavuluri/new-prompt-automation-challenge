"""Shared LCEL chain builder, client caching, async execution, and repair helpers."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Generic, Literal, TypeVar, cast

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.outputs import LLMResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from prompt_automation.config import Settings
from prompt_automation.exceptions import (
    ConfigurationError,
    GuardrailViolationError,
    LLMInvocationError,
    OutputParsingError,
    PromptAutomationError,
)
from prompt_automation.llm.factory import create_chat_model
from prompt_automation.logging_config import log_task_event
from prompt_automation.schemas.common import RunMetadata, TaskReport
from prompt_automation.security.guardrails import validate_output
from prompt_automation.security.sanitizer import sanitize_input
from prompt_automation.utils.retry import (
    compute_backoff_delay,
    is_auth_error,
    is_transient_error,
)

ReportT = TypeVar("ReportT", bound=TaskReport)
TaskName = Literal["ecommerce", "medical", "quantum"]

_SAFETY_FINISH_REASONS: frozenset[str] = frozenset(
    {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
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


@dataclass(frozen=True)
class BatchFailure:
    """Represents a single failed item inside a partial-tolerant batch run."""

    index: int
    error_type: str
    message: str


@dataclass(frozen=True)
class BatchResult(Generic[ReportT]):
    """Outcome summary for batch execution preserving successful items."""

    succeeded: list[ReportT]
    failed: list[BatchFailure]


class _ExecutionMetricsCallback(BaseCallbackHandler):
    """Accumulate token usage and capture actual responding model across calls."""

    def __init__(self) -> None:
        super().__init__()
        self.token_usage: dict[str, int] = {}
        self.models_called: list[str] = []

    def _accumulate_usage(self, usage: dict[str, Any]) -> None:
        """Sum integer token counters instead of overwriting across retries."""
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int):
                self.token_usage[key] = self.token_usage.get(key, 0) + value

    def _record_model_name(self, metadata: dict[str, Any]) -> None:
        """Extract actual provider model identifier from response metadata."""
        for key in ("model_name", "model_version", "model"):
            candidate = metadata.get(key)
            if isinstance(candidate, str) and candidate.strip():
                self.models_called.append(candidate.strip())
                return

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Accumulate token usage and model provenance on each LLM end event."""
        if response.llm_output:
            self._record_model_name(response.llm_output)
            if isinstance(response.llm_output.get("token_usage"), dict):
                self._accumulate_usage(response.llm_output["token_usage"])
        for gen_list in response.generations:
            for gen in gen_list:
                message = getattr(gen, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if isinstance(usage, dict):
                    self._accumulate_usage(usage)
                resp_meta = getattr(message, "response_metadata", None)
                if isinstance(resp_meta, dict):
                    self._record_model_name(resp_meta)


@dataclass
class ChainRegistry:
    """Caches chat clients and compiled LCEL chains to avoid rebuilding per call."""

    _model_cache: dict[tuple[Any, ...], BaseChatModel] = field(default_factory=dict)
    _chain_cache: dict[tuple[Any, ...], Runnable[dict[str, Any], Any]] = field(
        default_factory=dict
    )

    def get_models(
        self,
        settings: Settings,
        *,
        max_output_tokens: int,
        llm: BaseChatModel | None = None,
        fallback_llm: BaseChatModel | None = None,
    ) -> tuple[BaseChatModel, BaseChatModel | None]:
        """Return cached or injected primary and fallback chat models."""
        if llm is not None:
            return llm, fallback_llm

        primary_key = (
            settings.model_name,
            settings.temperature,
            settings.thinking_level,
            max_output_tokens,
            settings.request_timeout,
            settings.enable_llm_cache,
        )
        if primary_key not in self._model_cache:
            self._model_cache[primary_key] = create_chat_model(
                settings, max_output_tokens=max_output_tokens
            )
        primary = self._model_cache[primary_key]

        if fallback_llm is not None:
            return primary, fallback_llm
        if settings.fallback_model_name == settings.model_name:
            return primary, None

        fb_key = (
            settings.fallback_model_name,
            settings.temperature,
            settings.thinking_level,
            max_output_tokens,
            settings.request_timeout,
            settings.enable_llm_cache,
        )
        if fb_key not in self._model_cache:
            self._model_cache[fb_key] = create_chat_model(
                settings,
                model_name=settings.fallback_model_name,
                max_output_tokens=max_output_tokens,
            )
        return primary, self._model_cache[fb_key]

    def get_chain(
        self,
        *,
        task_name: TaskName,
        prompt: ChatPromptTemplate,
        schema: type[ReportT],
        settings: Settings,
        llm: BaseChatModel | None = None,
        fallback_llm: BaseChatModel | None = None,
    ) -> tuple[
        Runnable[dict[str, Any], tuple[ReportT, str | None, dict[str, int]]],
        BaseChatModel,
        BaseChatModel | None,
    ]:
        """Return a cached or newly compiled LCEL chain alongside resolved models."""
        max_tokens = settings.max_tokens_for_task(task_name)
        primary, fallback = self.get_models(
            settings,
            max_output_tokens=max_tokens,
            llm=llm,
            fallback_llm=fallback_llm,
        )
        if llm is not None or fallback_llm is not None:
            chain = build_structured_chain(
                prompt,
                primary,
                schema,
                fallback_llm=fallback,
                max_retries=settings.max_retries,
            )
            return chain, primary, fallback

        cache_key = (
            task_name,
            settings.model_name,
            settings.fallback_model_name,
            settings.temperature,
            settings.thinking_level,
            max_tokens,
            settings.max_retries,
            settings.request_timeout,
        )
        if cache_key not in self._chain_cache:
            self._chain_cache[cache_key] = build_structured_chain(
                prompt,
                primary,
                schema,
                fallback_llm=fallback,
                max_retries=settings.max_retries,
            )
        return (
            cast(
                Runnable[dict[str, Any], tuple[ReportT, str | None, dict[str, int]]],
                self._chain_cache[cache_key],
            ),
            primary,
            fallback,
        )

    def clear(self) -> None:
        """Reset cached clients and chains (useful for testing or reconfig)."""
        self._model_cache.clear()
        self._chain_cache.clear()


_DEFAULT_REGISTRY = ChainRegistry()


def get_default_registry() -> ChainRegistry:
    """Return the process-wide reusable ``ChainRegistry``."""
    return _DEFAULT_REGISTRY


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


def _extract_model_from_raw(raw: Any) -> str | None:
    """Read actual responding model identifier from provider response metadata."""
    metadata = getattr(raw, "response_metadata", {}) or {}
    for key in ("model_name", "model_version", "model"):
        val = metadata.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_usage_from_raw(raw: Any) -> dict[str, int]:
    """Extract integer token counters from an AIMessage's ``usage_metadata``."""
    usage = getattr(raw, "usage_metadata", None)
    if not isinstance(usage, dict):
        return {}
    return {
        key: usage[key]
        for key in ("input_tokens", "output_tokens", "total_tokens")
        if isinstance(usage.get(key), int)
    }


def _unwrap_structured_output(
    payload: Any, schema: type[ReportT]
) -> tuple[ReportT, str | None, dict[str, int]]:
    """Extract validated report, actual model, and token metadata from ``include_raw=True``."""
    if isinstance(payload, schema):
        return payload, None, {}
    if not isinstance(payload, dict):
        raise OutputParsingError(
            f"Unexpected structured output container type: {type(payload).__name__}."
        )

    raw = payload.get("raw")
    _check_raw_response(raw)
    raw_model = _extract_model_from_raw(raw)
    raw_usage = _extract_usage_from_raw(raw)

    parsing_error = payload.get("parsing_error")
    if parsing_error is not None:
        cause = parsing_error if isinstance(parsing_error, BaseException) else None
        raise OutputParsingError(
            f"Failed to parse model output into {schema.__name__}: {parsing_error}",
            token_usage=raw_usage,
        ) from cause

    parsed = payload.get("parsed")
    if parsed is None:
        if not getattr(raw, "content", None) and not getattr(raw, "tool_calls", None):
            raise LLMInvocationError("Model returned an empty response.")
        raise OutputParsingError(
            f"Model produced no parsed {schema.__name__} object.",
            token_usage=raw_usage,
        )

    if not isinstance(parsed, schema):
        raise OutputParsingError(
            f"Parsed output type mismatch: expected {schema.__name__}, "
            f"got {type(parsed).__name__}.",
            token_usage=raw_usage,
        )
    return parsed, raw_model, raw_usage


def _classify_execution_error(err: BaseException) -> PromptAutomationError:
    """Map low-level provider, timeout, or parsing errors into custom hierarchy."""
    if isinstance(err, PromptAutomationError):
        return err
    if is_auth_error(err):
        return ConfigurationError(
            "Gemini API authentication failed. Verify GOOGLE_API_KEY."
        )
    if isinstance(err, TimeoutError):
        return LLMInvocationError(f"LLM execution timed out: {err}")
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
) -> Runnable[dict[str, Any], tuple[ReportT, str | None, dict[str, int]]]:
    """Build an LCEL structured-output chain with bounded retries and fallback."""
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
        resilient_llm = resilient_llm.with_fallbacks(
            [fallback_structured],
            exceptions_to_handle=(Exception,),
        )

    extractor: RunnableLambda[Any, tuple[ReportT, str | None, dict[str, int]]] = (
        RunnableLambda(lambda payload: _unwrap_structured_output(payload, schema))
    )
    return cast(
        Runnable[dict[str, Any], tuple[ReportT, str | None, dict[str, int]]],
        prompt | resilient_llm | extractor,
    )


def _resolve_provenance(
    *,
    raw_model: str | None,
    callback: _ExecutionMetricsCallback,
    primary_model: BaseChatModel,
    fallback_model: BaseChatModel | None,
    default_model_name: str,
) -> tuple[str, bool]:
    """Determine actual responding model name and whether fallback was used."""
    primary_name = str(getattr(primary_model, "model", default_model_name))
    fallback_name = (
        str(getattr(fallback_model, "model", "")) if fallback_model is not None else ""
    )
    actual = raw_model or (
        callback.models_called[-1] if callback.models_called else primary_name
    )
    used_fallback = bool(fallback_name) and (
        actual == fallback_name
        or (
            len(callback.models_called) > 0
            and callback.models_called[-1] != primary_name
        )
    )
    return actual, used_fallback


def _finalize_report(
    report: ReportT,
    *,
    prompt_version: str,
    model_used: str,
    latency_ms: float,
    token_usage: dict[str, int],
    used_fallback: bool,
) -> ReportT:
    """Re-validate report with operational provenance and run output guardrails."""
    meta = RunMetadata(
        run_id=uuid.uuid4().hex[:12],
        generated_at=datetime.now(UTC).isoformat(),
        latency_ms=round(latency_ms, 2),
        token_usage=token_usage,
        used_fallback=used_fallback,
    )
    validated_with_meta = type(report).model_validate(
        {
            **report.model_dump(),
            "prompt_version": prompt_version,
            "model_used": model_used,
            "run_metadata": meta.model_dump(),
        }
    )
    return validate_output(validated_with_meta)


def _build_runnable_config(
    *,
    task_name: TaskName,
    prompt_version: str,
    callback: _ExecutionMetricsCallback | None = None,
    max_concurrency: int | None = None,
) -> RunnableConfig:
    """Construct RunnableConfig with tracing tags, metadata, and callbacks."""
    cfg = RunnableConfig(
        run_name=f"prompt-automation-{task_name}",
        tags=["prompt-automation", task_name, prompt_version],
        metadata={"task": task_name, "prompt_version": prompt_version},
    )
    if callback is not None:
        cfg["callbacks"] = [callback]
    if max_concurrency is not None:
        cfg["max_concurrency"] = max_concurrency
    return cfg


def _build_repair_payload(
    cleaned_input: str, prompt_version: str, error: BaseException
) -> dict[str, Any]:
    """Create prompt inputs requesting repair of a validation or guardrail failure."""
    return {
        "user_input": cleaned_input,
        "prompt_version": prompt_version,
        "repair_messages": [
            HumanMessage(
                content=(
                    f"Your previous output failed validation ({type(error).__name__}: "
                    f"{error}). Regenerate the complete JSON adhering strictly to all "
                    "schema constraints and safety rules."
                )
            )
        ],
    }


def _merge_token_usage(
    accumulated: dict[str, int],
    callback: _ExecutionMetricsCallback,
    raw_usage: dict[str, int],
) -> dict[str, int]:
    """Return summed token usage, preferring callback metrics when emitted."""
    if callback.token_usage:
        return dict(callback.token_usage)
    for key, val in raw_usage.items():
        accumulated[key] = accumulated.get(key, 0) + val
    return dict(accumulated)


def _record_failed_attempt_tokens(
    accumulated: dict[str, int], err: BaseException
) -> None:
    """Preserve token counts emitted before an OutputParsingError."""
    if isinstance(err, OutputParsingError) and err.token_usage:
        for key, val in err.token_usage.items():
            accumulated[key] = accumulated.get(key, 0) + val


def _invoke_with_repair(
    *,
    chain: Runnable[dict[str, Any], tuple[ReportT, str | None, dict[str, int]]],
    cleaned_input: str,
    prompt_version: str,
    settings: Settings,
    config: RunnableConfig,
    callback: _ExecutionMetricsCallback,
    primary: BaseChatModel,
    fallback: BaseChatModel | None,
) -> ReportT:
    """Execute chain synchronously with bounded repair re-ask on parse/guardrail failure."""
    payload: dict[str, Any] = {
        "user_input": cleaned_input,
        "prompt_version": prompt_version,
    }
    start = time.perf_counter()
    accumulated_raw_usage: dict[str, int] = {}
    last_error: PromptAutomationError | None = None

    for attempt in range(settings.max_repair_attempts + 1):
        try:
            report, raw_model, raw_usage = chain.invoke(payload, config=config)
            token_usage = _merge_token_usage(accumulated_raw_usage, callback, raw_usage)
            model_used, used_fallback = _resolve_provenance(
                raw_model=raw_model,
                callback=callback,
                primary_model=primary,
                fallback_model=fallback,
                default_model_name=settings.model_name,
            )
            return _finalize_report(
                report,
                prompt_version=prompt_version,
                model_used=model_used,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                token_usage=token_usage,
                used_fallback=used_fallback,
            )
        except (OutputParsingError, GuardrailViolationError) as err:
            _record_failed_attempt_tokens(accumulated_raw_usage, err)
            last_error = err
            if attempt >= settings.max_repair_attempts:
                raise
            time.sleep(
                compute_backoff_delay(attempt, base_seconds=0.1, max_seconds=0.5)
            )
            payload = _build_repair_payload(cleaned_input, prompt_version, err)
        except Exception as err:
            raise _classify_execution_error(err) from err

    raise last_error or OutputParsingError("Chain failed without returning a report.")


async def _ainvoke_with_repair(
    *,
    chain: Runnable[dict[str, Any], tuple[ReportT, str | None, dict[str, int]]],
    cleaned_input: str,
    prompt_version: str,
    settings: Settings,
    config: RunnableConfig,
    callback: _ExecutionMetricsCallback,
    primary: BaseChatModel,
    fallback: BaseChatModel | None,
) -> ReportT:
    """Execute chain asynchronously with bounded repair re-ask and overall timeout."""
    payload: dict[str, Any] = {
        "user_input": cleaned_input,
        "prompt_version": prompt_version,
    }
    start = time.perf_counter()
    accumulated_raw_usage: dict[str, int] = {}
    last_error: PromptAutomationError | None = None

    for attempt in range(settings.max_repair_attempts + 1):
        try:
            report, raw_model, raw_usage = await asyncio.wait_for(
                chain.ainvoke(payload, config=config),
                timeout=settings.overall_timeout,
            )
            token_usage = _merge_token_usage(accumulated_raw_usage, callback, raw_usage)
            model_used, used_fallback = _resolve_provenance(
                raw_model=raw_model,
                callback=callback,
                primary_model=primary,
                fallback_model=fallback,
                default_model_name=settings.model_name,
            )
            return _finalize_report(
                report,
                prompt_version=prompt_version,
                model_used=model_used,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                token_usage=token_usage,
                used_fallback=used_fallback,
            )
        except (OutputParsingError, GuardrailViolationError) as err:
            _record_failed_attempt_tokens(accumulated_raw_usage, err)
            last_error = err
            if attempt >= settings.max_repair_attempts:
                raise
            await asyncio.sleep(
                compute_backoff_delay(attempt, base_seconds=0.1, max_seconds=0.5)
            )
            payload = _build_repair_payload(cleaned_input, prompt_version, err)
        except Exception as err:
            raise _classify_execution_error(err) from err

    raise last_error or OutputParsingError(
        "Async chain failed without returning a report."
    )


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
    registry: ChainRegistry | None = None,
) -> ReportT:
    """Sanitize input, execute the cached LCEL chain, and enforce guardrails."""
    active_logger = logger or logging.getLogger("prompt_automation")
    active_registry = registry or _DEFAULT_REGISTRY
    cleaned_input = sanitize_input(user_input, max_length=settings.max_input_length)
    chain, primary, fallback = active_registry.get_chain(
        task_name=task_name,
        prompt=prompt,
        schema=schema,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
    )
    callback = _ExecutionMetricsCallback()
    config = _build_runnable_config(
        task_name=task_name, prompt_version=prompt_version, callback=callback
    )
    start = time.perf_counter()
    try:
        validated = _invoke_with_repair(
            chain=chain,
            cleaned_input=cleaned_input,
            prompt_version=prompt_version,
            settings=settings,
            config=config,
            callback=callback,
            primary=primary,
            fallback=fallback,
        )
    except PromptAutomationError:
        log_task_event(
            active_logger,
            "Task execution failed",
            task_name=task_name,
            status="error",
            model_name=settings.model_name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            token_usage=dict(callback.token_usage) or None,
            level=logging.ERROR,
        )
        raise

    used_fb = bool(validated.run_metadata and validated.run_metadata.used_fallback)
    log_task_event(
        active_logger,
        "Task execution completed",
        task_name=task_name,
        status="fallback" if used_fb else "ok",
        model_name=validated.model_used,
        latency_ms=(time.perf_counter() - start) * 1000.0,
        token_usage=dict(callback.token_usage) or None,
    )
    return validated


async def arun_task_chain(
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
    registry: ChainRegistry | None = None,
) -> ReportT:
    """Async counterpart to ``run_task_chain`` with overall timeout enforcement."""
    active_logger = logger or logging.getLogger("prompt_automation")
    active_registry = registry or _DEFAULT_REGISTRY
    cleaned_input = sanitize_input(user_input, max_length=settings.max_input_length)
    chain, primary, fallback = active_registry.get_chain(
        task_name=task_name,
        prompt=prompt,
        schema=schema,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
    )
    callback = _ExecutionMetricsCallback()
    config = _build_runnable_config(
        task_name=task_name, prompt_version=prompt_version, callback=callback
    )
    start = time.perf_counter()
    try:
        validated = await _ainvoke_with_repair(
            chain=chain,
            cleaned_input=cleaned_input,
            prompt_version=prompt_version,
            settings=settings,
            config=config,
            callback=callback,
            primary=primary,
            fallback=fallback,
        )
    except PromptAutomationError:
        log_task_event(
            active_logger,
            "Async task execution failed",
            task_name=task_name,
            status="error",
            model_name=settings.model_name,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            token_usage=dict(callback.token_usage) or None,
            level=logging.ERROR,
        )
        raise

    used_fb = bool(validated.run_metadata and validated.run_metadata.used_fallback)
    log_task_event(
        active_logger,
        "Async task execution completed",
        task_name=task_name,
        status="fallback" if used_fb else "ok",
        model_name=validated.model_used,
        latency_ms=(time.perf_counter() - start) * 1000.0,
        token_usage=dict(callback.token_usage) or None,
    )
    return validated


def _run_batch_item(
    *,
    index: int,
    task_name: TaskName,
    prompt_version: str,
    prompt: ChatPromptTemplate,
    schema: type[ReportT],
    user_input: str,
    settings: Settings,
    llm: BaseChatModel | None,
    fallback_llm: BaseChatModel | None,
    logger: logging.Logger,
    registry: ChainRegistry,
) -> ReportT | BatchFailure:
    """Execute one batch item safely, returning a ReportT or BatchFailure."""
    try:
        return run_task_chain(
            task_name=task_name,
            prompt_version=prompt_version,
            prompt=prompt,
            schema=schema,
            user_input=user_input,
            settings=settings,
            llm=llm,
            fallback_llm=fallback_llm,
            logger=logger,
            registry=registry,
        )
    except PromptAutomationError as err:
        return BatchFailure(
            index=index, error_type=type(err).__name__, message=str(err)
        )


def _split_batch_outcomes(
    outcomes: Sequence[ReportT | BatchFailure],
) -> BatchResult[ReportT]:
    """Partition per-item outcomes into succeeded reports and failures."""
    succeeded: list[ReportT] = []
    failed: list[BatchFailure] = []
    for item in outcomes:
        if isinstance(item, BatchFailure):
            failed.append(item)
        else:
            succeeded.append(item)
    return BatchResult(succeeded=succeeded, failed=failed)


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
    registry: ChainRegistry | None = None,
) -> BatchResult[ReportT]:
    """Run multiple inputs with bounded concurrency and per-item failure isolation."""
    active_logger = logger or logging.getLogger("prompt_automation")
    active_registry = registry or _DEFAULT_REGISTRY
    if not user_inputs:
        return BatchResult(succeeded=[], failed=[])

    start = time.perf_counter()
    workers = min(settings.batch_max_concurrency, len(user_inputs))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _run_batch_item,
                index=idx,
                task_name=task_name,
                prompt_version=prompt_version,
                prompt=prompt,
                schema=schema,
                user_input=item,
                settings=settings,
                llm=llm,
                fallback_llm=fallback_llm,
                logger=active_logger,
                registry=active_registry,
            )
            for idx, item in enumerate(user_inputs)
        ]
        outcomes = [future.result() for future in futures]

    result: BatchResult[ReportT] = _split_batch_outcomes(outcomes)
    log_task_event(
        active_logger,
        "Batch execution completed",
        task_name=task_name,
        status="ok" if not result.failed else "partial",
        model_name=settings.model_name,
        latency_ms=(time.perf_counter() - start) * 1000.0,
    )
    return result


async def arun_batch(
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
    registry: ChainRegistry | None = None,
) -> BatchResult[ReportT]:
    """Async counterpart to ``run_batch`` with semaphore-bounded concurrency."""
    active_logger = logger or logging.getLogger("prompt_automation")
    active_registry = registry or _DEFAULT_REGISTRY
    if not user_inputs:
        return BatchResult(succeeded=[], failed=[])

    semaphore = asyncio.Semaphore(settings.batch_max_concurrency)

    async def _run_one(idx: int, raw_text: str) -> ReportT | BatchFailure:
        async with semaphore:
            try:
                return await arun_task_chain(
                    task_name=task_name,
                    prompt_version=prompt_version,
                    prompt=prompt,
                    schema=schema,
                    user_input=raw_text,
                    settings=settings,
                    llm=llm,
                    fallback_llm=fallback_llm,
                    logger=active_logger,
                    registry=active_registry,
                )
            except PromptAutomationError as err:
                return BatchFailure(
                    index=idx, error_type=type(err).__name__, message=str(err)
                )

    start = time.perf_counter()
    outcomes = await asyncio.gather(
        *[_run_one(idx, item) for idx, item in enumerate(user_inputs)]
    )
    result: BatchResult[ReportT] = _split_batch_outcomes(outcomes)
    log_task_event(
        active_logger,
        "Async batch execution completed",
        task_name=task_name,
        status="ok" if not result.failed else "partial",
        model_name=settings.model_name,
        latency_ms=(time.perf_counter() - start) * 1000.0,
    )
    return result
