"""Pydantic output schema for Task 3: Quantum computing vs. AI comparison."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from prompt_automation.schemas.common import (
    CriticalityLevel,
    NonEmptyStr,
    TaskReport,
)


class ComparisonPoint(BaseModel):
    """Single comparison dimension contrasting AI and quantum computing."""

    dimension: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Comparison axis (e.g., Maturity, Availability & Cost).",
    )
    ai_assessment: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Assessment of classical/modern AI for this dimension.",
    )
    quantum_assessment: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Assessment of current quantum computing for this dimension.",
    )


class CriticalityComparison(BaseModel):
    """Exactly 5 AI-vs-Quantum comparison points for one criticality level."""

    criticality: CriticalityLevel = Field(
        ...,
        description="Criticality tier being evaluated (low, medium, or high).",
    )
    verdict: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Summary verdict for AI vs quantum suitability at this tier.",
    )
    comparisons: list[ComparisonPoint] = Field(
        ...,
        min_length=5,
        max_length=5,
        description=(
            "Exactly 5 comparison items covering maturity, availability and cost, "
            "problem suitability, error rates and reliability, and tooling and talent."
        ),
    )


class QuantumReport(TaskReport):
    """Structured comparison of AI vs quantum computing across criticality tiers."""

    task_name: Literal["quantum"] = "quantum"
    criticality: CriticalityLevel = CriticalityLevel.HIGH
    technology_state_note: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Statement that this assessment reflects the current state of quantum tech.",
    )
    low_criticality: CriticalityComparison = Field(
        ...,
        description="5-point AI vs quantum comparison for low-criticality workloads.",
    )
    medium_criticality: CriticalityComparison = Field(
        ...,
        description="5-point AI vs quantum comparison for medium-criticality workloads.",
    )
    high_criticality: CriticalityComparison = Field(
        ...,
        description="5-point AI vs quantum comparison for high-criticality workloads.",
    )
    overall_recommendation: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Practical guidance on when to use AI vs narrow quantum optimization.",
    )
