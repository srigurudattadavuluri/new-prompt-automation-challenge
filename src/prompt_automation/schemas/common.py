"""Shared Pydantic schema components and validation helpers."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field


class RiskLevel(StrEnum):
    """Discrete severity level for identified operational or safety risks."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CriticalityLevel(StrEnum):
    """System criticality tier used across task evaluations."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def require_non_empty_text(value: str) -> str:
    """Validate that a string contains non-whitespace characters."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Text field must not be empty or whitespace-only.")
    return cleaned


def require_non_empty_list_items(values: list[str]) -> list[str]:
    """Validate that every item in a string list is non-empty after stripping."""
    cleaned_items: list[str] = []
    for item in values:
        cleaned = item.strip()
        if not cleaned:
            raise ValueError("List items must not be empty or whitespace-only.")
        cleaned_items.append(cleaned)
    return cleaned_items


NonEmptyStr = Annotated[str, AfterValidator(require_non_empty_text)]
NonEmptyStrList = Annotated[list[str], AfterValidator(require_non_empty_list_items)]


class RunMetadata(BaseModel):
    """Operational provenance and performance metrics attached to each report."""

    run_id: NonEmptyStr = Field(..., min_length=1, description="Unique execution ID.")
    generated_at: NonEmptyStr = Field(
        ..., min_length=1, description="UTC ISO-8601 generation timestamp."
    )
    latency_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="End-to-end execution latency in milliseconds.",
    )
    token_usage: dict[str, int] = Field(
        default_factory=dict,
        description="Accumulated token usage across attempts, fallbacks, and repairs.",
    )
    used_fallback: bool = Field(
        default=False,
        description="Whether a fallback model produced the final report.",
    )


class RiskItem(BaseModel):
    """Structured risk entry pairing a risk description with severity and mitigation."""

    description: NonEmptyStr = Field(
        ..., min_length=1, description="Clear description of the risk."
    )
    severity: RiskLevel = Field(..., description="Risk severity: low, medium, or high.")
    mitigation: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Concrete engineering or process control to reduce the risk.",
    )


class ProsCons(BaseModel):
    """Balanced pros and cons container with non-empty item validation."""

    pros: NonEmptyStrList = Field(
        ..., min_length=1, description="Benefits or advantages."
    )
    cons: NonEmptyStrList = Field(
        ..., min_length=1, description="Drawbacks or limitations."
    )


class TaskReport(BaseModel):
    """Base schema shared by all structured task evaluation reports."""

    task_name: NonEmptyStr = Field(
        ..., min_length=1, description="Canonical task identifier."
    )
    criticality: CriticalityLevel = Field(..., description="Task criticality tier.")
    prompt_version: NonEmptyStr = Field(
        default="v1.0",
        min_length=1,
        description="Version tag of the prompt template used.",
    )
    model_used: NonEmptyStr = Field(
        default="gemini-3.5-flash",
        min_length=1,
        description="Actual model identifier that produced this report.",
    )
    summary: NonEmptyStr = Field(
        ..., min_length=1, description="Executive summary of findings."
    )
    uncertainty_notes: NonEmptyStrList = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Explicit statements of assumptions, limits, or uncertainty.",
    )
    human_review_required: bool = Field(
        default=True,
        description="Whether human-in-the-loop review is required before action.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-blocking guardrail advisories attached during validation.",
    )
    run_metadata: RunMetadata | None = Field(
        default=None,
        description="Execution provenance, latency, and token metrics.",
    )
