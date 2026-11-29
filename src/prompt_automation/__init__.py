"""Prompt Automation Challenge package.

Provides a modular, type-safe LangChain + Gemini pipeline for evaluating
AI and quantum feasibility across e-commerce, medical, and quantum domains.
"""

from prompt_automation.exceptions import (
    ConfigurationError,
    GuardrailViolationError,
    InputValidationError,
    LLMInvocationError,
    OutputParsingError,
    PromptAutomationError,
    ReportWriteError,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ConfigurationError",
    "GuardrailViolationError",
    "InputValidationError",
    "LLMInvocationError",
    "OutputParsingError",
    "PromptAutomationError",
    "ReportWriteError",
]
