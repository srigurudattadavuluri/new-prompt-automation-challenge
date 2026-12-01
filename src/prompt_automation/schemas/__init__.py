"""Typed Pydantic output schemas for all automation evaluation tasks."""

from prompt_automation.schemas.common import (
    CriticalityLevel,
    ProsCons,
    RiskItem,
    RiskLevel,
    RunMetadata,
    TaskReport,
)
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.schemas.quantum import (
    ComparisonPoint,
    CriticalityComparison,
    QuantumReport,
)

ReportUnion = EcommerceReport | MedicalReport | QuantumReport

__all__ = [
    "ComparisonPoint",
    "CriticalityComparison",
    "CriticalityLevel",
    "EcommerceReport",
    "MedicalReport",
    "ProsCons",
    "QuantumReport",
    "ReportUnion",
    "RiskItem",
    "RiskLevel",
    "RunMetadata",
    "TaskReport",
]
