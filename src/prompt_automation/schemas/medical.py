"""Pydantic output schema for Task 2: Medical AI automation feasibility."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from prompt_automation.schemas.common import (
    CriticalityLevel,
    NonEmptyStr,
    NonEmptyStrList,
    ProsCons,
    RiskItem,
    TaskReport,
)


class MedicalReport(TaskReport, ProsCons):
    """Structured safety and decision-support report for medical AI automation."""

    task_name: Literal["medical"] = "medical"
    criticality: CriticalityLevel = CriticalityLevel.HIGH
    is_feasible_autonomous: bool = Field(
        ...,
        description="Whether fully autonomous clinical action is safe (expected False).",
    )
    is_feasible_decision_support: bool = Field(
        ...,
        description="Whether supervised clinical decision support is feasible.",
    )
    safety_verdict: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Clear verdict stating decision support vs autonomous limits.",
    )
    disclaimer: NonEmptyStr = Field(
        ...,
        min_length=1,
        description="Mandatory notice: decision support only, requires clinician review.",
    )
    pros: NonEmptyStrList = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Exactly 5 advantages of supervised AI decision support.",
    )
    cons: NonEmptyStrList = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Exactly 5 drawbacks or hazards in medical AI deployment.",
    )
    risks: list[RiskItem] = Field(
        ...,
        min_length=4,
        max_length=8,
        description="Structured clinical, privacy, and liability risks.",
    )
    mitigations: NonEmptyStrList = Field(
        ...,
        min_length=4,
        max_length=8,
        description="Required clinical governance, grounding, and privacy controls.",
    )
    compliance_frameworks: NonEmptyStrList = Field(
        ...,
        min_length=2,
        max_length=6,
        description="Applicable regulatory standards (e.g., HIPAA, DPDP Act 2023).",
    )
