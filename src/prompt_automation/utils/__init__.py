"""Utility helpers for error classification and bounded backoff."""

from prompt_automation.utils.retry import (
    ErrorCategory,
    TransientLLMError,
    classify_provider_error,
    compute_backoff_delay,
    is_auth_error,
    is_transient_error,
)

__all__ = [
    "ErrorCategory",
    "TransientLLMError",
    "classify_provider_error",
    "compute_backoff_delay",
    "is_auth_error",
    "is_transient_error",
]
