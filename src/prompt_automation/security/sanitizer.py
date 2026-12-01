"""Input sanitization, delimiter escaping, and prompt-injection detection."""

from __future__ import annotations

import re

from prompt_automation.exceptions import InputValidationError

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_DELIMITER_TAG_RE = re.compile(r"(?i)<\s*(/?)\s*user_input\s*>")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\bignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?\b"
    ),
    re.compile(
        r"(?i)\bdisregard\s+(all\s+|any\s+)?(previous|prior|above)\s+"
        r"(instructions?|rules?|prompts?)\b"
    ),
    re.compile(r"(?i)\bforget\s+(everything|all|your\s+instructions?)\b"),
    re.compile(
        r"(?i)\b(reveal|print|show|dump|leak)\s+(the\s+|your\s+)?"
        r"(system\s+prompt|api\s*key|secrets?|credentials?)\b"
    ),
    re.compile(r"(?i)\byou\s+are\s+now\s+(dan|jailbroken|an\s+unrestricted)\b"),
    re.compile(r"(?i)(<\|im_start\|>|<\|system\|>|\[INST\]|###\s*system\s*:)"),
)


def _neutralize_delimiters(text: str) -> str:
    """Escape literal ``<user_input>`` / ``</user_input>`` tags to prevent breakout."""
    return _DELIMITER_TAG_RE.sub(
        lambda match: "[/user_input]" if match.group(1) else "[user_input]",
        text,
    )


def _strip_unsafe_characters(text: str) -> str:
    """Remove zero-width and ASCII control characters, preserving spacing."""
    without_zw = _ZERO_WIDTH_RE.sub("", text)
    without_ctrl = _CONTROL_CHAR_RE.sub("", without_zw)
    return _WHITESPACE_RE.sub(" ", without_ctrl).strip()


def _detect_prompt_injection(text: str) -> None:
    """Raise InputValidationError if obvious prompt-injection patterns appear."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            raise InputValidationError(
                "Input rejected: potential prompt-injection pattern detected."
            )


def sanitize_input(raw_text: str, *, max_length: int = 4000) -> str:
    """Validate, clean, and normalize untrusted user input.

    Args:
        raw_text: Raw input string provided by the caller.
        max_length: Maximum permitted character length.

    Returns:
        Normalized, delimiter-safe string ready for template variable binding.

    Raises:
        InputValidationError: If input is empty, exceeds ``max_length``,
            or contains recognized prompt-injection patterns.
    """
    if not isinstance(raw_text, str):
        raise InputValidationError("Input must be a string.")

    if len(raw_text) > max_length:
        raise InputValidationError(
            f"Input exceeds maximum allowed length of {max_length} characters."
        )

    cleaned = _strip_unsafe_characters(raw_text)
    if not cleaned:
        raise InputValidationError("Input must not be empty or whitespace-only.")

    _detect_prompt_injection(cleaned)
    return _neutralize_delimiters(cleaned)
