"""Typed error classification and bounded exponential backoff helpers.

Classifies SDK errors by typed exception class, HTTP status code, and gRPC
status string before falling back to strict word-boundary checks. Daily quota
exhaustion is treated as non-retryable so fallbacks or failures happen fast
instead of sleeping on a depleted daily budget.
"""

from __future__ import annotations

import re
import secrets
from typing import Literal

import httpx
from google.genai import errors as genai_errors

ErrorCategory = Literal[
    "auth",
    "daily_quota",
    "rate_limit",
    "transient",
    "client_error",
    "unknown",
]


class TransientLLMError(Exception):
    """Internal marker exception representing a retry-eligible transient error."""


_DAILY_QUOTA_MARKERS: tuple[str, ...] = (
    "per day",
    "per_day",
    "daily",
    "billing",
    "free_tier",
    "exceeded your current quota",
    "quota_limit_value",
)
_AUTH_STATUSES: frozenset[str] = frozenset({"UNAUTHENTICATED", "PERMISSION_DENIED"})
_TRANSIENT_STATUSES: frozenset[str] = frozenset(
    {"DEADLINE_EXCEEDED", "UNAVAILABLE", "INTERNAL", "ABORTED"}
)
_TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({408, 500, 502, 503, 504})

_AUTH_RE = re.compile(
    r"(?i)(?:\b(?:401|403)\b|\b(?:unauthenticated|permission_denied)\b|invalid\s+api[_ ]key)"
)
_RATE_LIMIT_RE = re.compile(
    r"(?i)(?:\b429\b|\bresource_exhausted\b|\brate[_ ]limit(?:ed|s)?\b|\btoo\s+many\s+requests\b)"
)
_TRANSIENT_RE = re.compile(
    r"(?i)(?:\b(?:408|500|502|503|504)\b|\btimed?\s*out\b|\bconnection\s+reset\b|\bunavailable\b)"
)


def _is_daily_quota_message(message: str) -> bool:
    """Return True when a 429/RESOURCE_EXHAUSTED error indicates daily or billing depletion."""
    lowered = message.lower()
    return any(marker in lowered for marker in _DAILY_QUOTA_MARKERS)


def _classify_status_code(code: int, status_text: str, message: str) -> ErrorCategory:
    """Map an explicit numeric HTTP status code and gRPC status string."""
    upper_status = status_text.upper()
    if code in {401, 403} or upper_status in _AUTH_STATUSES:
        return "auth"
    if code == 429 or upper_status == "RESOURCE_EXHAUSTED":
        return "daily_quota" if _is_daily_quota_message(message) else "rate_limit"
    if code in _TRANSIENT_STATUS_CODES or upper_status in _TRANSIENT_STATUSES:
        return "transient"
    if 400 <= code < 500:
        return "client_error"
    if 500 <= code < 600:
        return "transient"
    return "unknown"


def classify_provider_error(exc: BaseException) -> tuple[bool, ErrorCategory]:
    """Classify a provider or transport exception as ``(is_retryable, category)``.

    Args:
        exc: Raised exception instance.

    Returns:
        Tuple of ``(retryable, category)``.
    """
    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.ConnectError,
            TransientLLMError,
        ),
    ):
        return True, "transient"

    if isinstance(exc, genai_errors.APIError):
        code = int(getattr(exc, "code", 0) or 0)
        status = str(getattr(exc, "status", "") or "")
        msg = str(getattr(exc, "message", "") or exc)
        category = _classify_status_code(code, status, msg)
        return category in {"rate_limit", "transient"}, category

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code > 0:
        category = _classify_status_code(
            status_code, str(getattr(exc, "status", "") or ""), str(exc)
        )
        return category in {"rate_limit", "transient"}, category

    text = str(exc)
    if _AUTH_RE.search(text):
        return False, "auth"
    if _RATE_LIMIT_RE.search(text):
        if _is_daily_quota_message(text):
            return False, "daily_quota"
        return True, "rate_limit"
    if _TRANSIENT_RE.search(text):
        return True, "transient"
    return False, "unknown"


def is_transient_error(exc: BaseException) -> bool:
    """Return True only for retry-eligible transient or per-minute rate-limit errors."""
    retryable, _ = classify_provider_error(exc)
    return retryable


def is_auth_error(exc: BaseException) -> bool:
    """Return True when an exception represents an authentication/permission failure."""
    _, category = classify_provider_error(exc)
    return category == "auth"


def compute_backoff_delay(
    attempt: int,
    *,
    base_seconds: float = 0.25,
    max_seconds: float = 4.0,
) -> float:
    """Compute bounded exponential backoff with jitter.

    Uses ``secrets.randbelow`` rather than ``random`` to avoid security linter
    warnings while preserving bounded jitter.
    """
    clamped_attempt = max(0, attempt)
    exponential = min(max_seconds, base_seconds * (2**clamped_attempt))
    jitter_fraction = secrets.randbelow(1000) / 1000.0
    return float(exponential * (0.5 + 0.5 * jitter_fraction))
