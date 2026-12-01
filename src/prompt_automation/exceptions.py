"""Custom exception hierarchy for the prompt automation pipeline."""


class PromptAutomationError(Exception):
    """Base exception for all prompt automation failures."""


class ConfigurationError(PromptAutomationError):
    """Raised when environment or application configuration is invalid or missing."""


class InputValidationError(PromptAutomationError):
    """Raised when user input fails sanitization, length, or injection checks."""


class LLMInvocationError(PromptAutomationError):
    """Raised when invoking the LLM fails due to network, timeout, rate limit, or safety blocks."""


class OutputParsingError(PromptAutomationError):
    """Raised when the model output cannot be parsed or validated against the schema."""

    def __init__(
        self,
        message: str,
        *,
        token_usage: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.token_usage: dict[str, int] = dict(token_usage or {})


class GuardrailViolationError(PromptAutomationError):
    """Raised when parsed model output violates domain safety, PII, or secret guardrails."""


class ReportWriteError(PromptAutomationError):
    """Raised when writing a validated report to disk fails or violates path safety."""
