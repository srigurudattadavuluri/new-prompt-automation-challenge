"""Pydantic output schema for Task 1: E-commerce AI automation feasibility."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prompt_automation.schemas.common import (
    CriticalityLevel,
    NonEmptyStr,
    NonEmptyStrList,
    RiskItem,
    TaskReport,
)


class EcommerceReport(TaskReport):
    """Structured feasibility and risk report for e-commerce AI automation."""

    task_name: Literal["ecommerce"] = "ecommerce"
    criticality: CriticalityLevel = CriticalityLevel.MEDIUM
    is_feasible: bool = Field(
        ...,
        description="Whether AI automation is practical for e-commerce workflows.",
    )
    feasibility_rationale: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Justification for feasibility under medium criticality.",
    )
    use_cases: NonEmptyStrList = Field(
        ...,
        min_length=4,
        max_length=6,
        description="Concrete e-commerce workflows suitable for AI automation.",
    )
    risks: list[RiskItem] = Field(
        ...,
        min_length=4,
        max_length=8,
        description="Key operational, security, and financial risks.",
    )
    mitigations: NonEmptyStrList = Field(
        ...,
        min_length=4,
        max_length=8,
        description="Recommended safeguards such as RAG, human approvals, and PII masking.",
    )
    human_in_the_loop_recommendation: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Guidance on where humans must approve high-impact actions.",
    )
