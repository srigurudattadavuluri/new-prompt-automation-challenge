"""Structured logging configuration with automatic secret redaction.

Never logs API keys or raw user input; records operational metadata such as
task names, latencies, model names, and token usage.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)(google_api_key|api_key|token|secret)\s*[=:]\s*\S+"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]+"),
)


def _redact_secrets(text: str) -> str:
    """Mask credential-like substrings in log text."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips credential patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize record message and string arguments before emission."""
        if isinstance(record.msg, str):
            record.msg = _redact_secrets(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(
                _redact_secrets(arg) if isinstance(arg, str) else arg
                for arg in record.args
            )
        return True


class JsonFormatter(logging.Formatter):
    """Emit log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as a JSON string containing safe metadata."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _redact_secrets(record.getMessage()),
        }
        metadata = getattr(record, "metadata", None)
        if isinstance(metadata, dict):
            payload["metadata"] = {
                key: _redact_secrets(val) if isinstance(val, str) else val
                for key, val in metadata.items()
            }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the package root logger.

    Args:
        level: Log level name (DEBUG, INFO, WARNING, ERROR).

    Returns:
        Configured ``prompt_automation`` logger instance.
    """
    logger = logging.getLogger("prompt_automation")
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(resolved_level)
    logger.propagate = False

    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(resolved_level)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(SecretRedactingFilter())
    logger.addHandler(handler)
    return logger


def log_task_event(
    logger: logging.Logger,
    event: str,
    *,
    task_name: str,
    status: str = "ok",
    model_name: str | None = None,
    latency_ms: float | None = None,
    token_usage: dict[str, Any] | None = None,
    level: int = logging.INFO,
) -> None:
    """Log operational metadata for a pipeline task without sensitive payloads.

    Args:
        logger: Target logger instance.
        event: Short event description.
        task_name: Pipeline task identifier.
        status: Outcome status (e.g., ``ok``, ``error``, ``fallback``).
        model_name: Model identifier used for the call, if known.
        latency_ms: Elapsed call duration in milliseconds.
        token_usage: Optional token count metadata dictionary.
        level: Logging severity level.
    """
    metadata: dict[str, Any] = {"task": task_name, "status": status}
    if model_name is not None:
        metadata["model_name"] = model_name
    if latency_ms is not None:
        metadata["latency_ms"] = round(latency_ms, 2)
    if token_usage is not None:
        metadata["token_usage"] = token_usage
    logger.log(level, event, extra={"metadata": metadata})
