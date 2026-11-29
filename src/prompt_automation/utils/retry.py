"""Transient error detection and exponential backoff with jitter helpers.

Retries are strictly scoped to rate limits (HTTP 429), timeouts, and transient
network/server errors. Authentication, configuration, and validation errors are
never retried.
"""

from __future__ import annotations

import secrets


class TransientLLMError(Exception):
    """Internal wrapper indicating a transient error eligible for LCEL retry."""


_TRANSIENT_MARKERS: tuple[str, ...] = (
    "429",
    "rate limit",
    "resource_exhausted",
    "quota",
    "timeout",
    "timed out",
    "503",
    "502",
    "504",
    "unavailable",
    "connection reset",
    "temporarily unavailable",
)

_NON_RETRYABLE_MARKERS: tuple[str, ...] = (
    "api_key",
    "api key",
    "401",
    "403",
    "permission_denied",
    "unauthenticated",
    "invalid_argument",
    "validation",
)


def is_transient_error(exc: BaseException) -> bool:
    """Return True if an exception represents a transient network, timeout, or 429 error.

    Args:
        exc: Caught exception instance.

    Returns:
        ``True`` when retrying is safe and appropriate, ``False`` otherwise.
    """
    if isinstance(exc, (TimeoutError, ConnectionError, TransientLLMError)):
        return True

    message = str(exc).lower()
    if any(marker in message for marker in _NON_RETRYABLE_MARKERS):
        return False
    return any(marker in message for marker in _TRANSIENT_MARKERS)


def compute_backoff_delay(
    attempt: int,
    *,
    base_seconds: float = 0.5,
    max_seconds: float = 8.0,
) -> float:
    """Compute bounded exponential backoff with jitter.

    Uses ``secrets.randbelow`` rather than ``random`` to avoid security linter
    warnings while adding deterministic-bounds jitter.

    Args:
        attempt: Zero-based retry attempt number.
        base_seconds: Initial delay multiplier in seconds.
        max_seconds: Upper cap on delay in seconds.

    Returns:
        Delay duration in seconds.
    """
    clamped_attempt = max(0, attempt)
    exponential = min(max_seconds, base_seconds * (2**clamped_attempt))
    jitter_fraction = secrets.randbelow(1000) / 1000.0
    return float(exponential * (0.5 + 0.5 * jitter_fraction))
