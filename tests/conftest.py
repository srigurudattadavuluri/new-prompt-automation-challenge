"""Shared pytest fixtures and deterministic LangChain fake chat models."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, SecretStr

from prompt_automation.chains.base import get_default_registry
from prompt_automation.config import Settings
from prompt_automation.schemas.common import CriticalityLevel, RiskItem, RiskLevel
from prompt_automation.schemas.ecommerce import EcommerceReport
from prompt_automation.schemas.medical import MedicalReport
from prompt_automation.schemas.quantum import (
    ComparisonPoint,
    CriticalityComparison,
    QuantumReport,
)


@pytest.fixture(autouse=True)
def _reset_default_registry() -> Iterator[None]:
    """Ensure cached clients/chains do not leak across unit tests."""
    get_default_registry().clear()
    yield
    get_default_registry().clear()


class FakeStructuredChatModel(GenericFakeChatModel):
    """Test double extending ``GenericFakeChatModel`` with ``with_structured_output``.

    Supports both sync and async invocation, optional artificial latency,
    token metadata, and model-name provenance emission.
    """

    model: str = "fake-gemini-model"
    structured_outcomes: list[Any] = []
    call_count: int = 0
    delay_seconds: float = 0.0

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        method: str | None = "json_schema",
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        """Return a Runnable emulating Gemini structured output parsing."""
        outcomes = list(self.structured_outcomes)
        model_ref = self
        lock = threading.Lock()

        def _build_result(raw_input: Any) -> Any:
            with lock:
                idx = model_ref.call_count
                model_ref.call_count += 1
            if idx >= len(outcomes):
                raise RuntimeError("No more fake outcomes configured.")
            outcome = outcomes[idx]
            if isinstance(outcome, BaseException):
                raise outcome
            if callable(outcome):
                outcome = outcome(raw_input)
            if include_raw:
                if isinstance(outcome, dict) and "raw" in outcome:
                    return outcome
                raw_msg = AIMessage(
                    content="{}",
                    response_metadata={"model_name": model_ref.model},
                    usage_metadata={
                        "input_tokens": 120,
                        "output_tokens": 240,
                        "total_tokens": 360,
                    },
                )
                return {"raw": raw_msg, "parsed": outcome, "parsing_error": None}
            return outcome

        def _sync_invoke(raw_input: Any) -> Any:
            if model_ref.delay_seconds > 0:
                time.sleep(model_ref.delay_seconds)
            return _build_result(raw_input)

        async def _async_invoke(raw_input: Any) -> Any:
            if model_ref.delay_seconds > 0:
                await asyncio.sleep(model_ref.delay_seconds)
            return _build_result(raw_input)

        return RunnableLambda(_sync_invoke, afunc=_async_invoke)


def make_fake_chat_model(
    outcomes: Sequence[Any],
    *,
    model: str = "fake-gemini-primary",
    delay_seconds: float = 0.0,
) -> FakeStructuredChatModel:
    """Construct a ``FakeStructuredChatModel`` backed by deterministic outcomes."""
    messages: Iterator[BaseMessage] = iter(
        [AIMessage(content="ok")] * max(1, len(outcomes))
    )
    return FakeStructuredChatModel(
        messages=messages,
        model=model,
        structured_outcomes=list(outcomes),
        delay_seconds=delay_seconds,
    )


@pytest.fixture
def sample_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings using a dummy non-real test key and temp outputs."""
    return Settings(
        google_api_key=SecretStr("dummy-unit-test-key-not-real"),
        model_name="gemini-3.5-flash",
        fallback_model_name="gemini-3.5-flash-lite",
        temperature=0.2,
        thinking_level="LOW",
        max_output_tokens=3072,
        max_retries=2,
        max_repair_attempts=1,
        request_timeout=15.0,
        overall_timeout=30.0,
        max_input_length=4000,
        batch_max_concurrency=3,
        enable_llm_cache=False,
        log_level="INFO",
        outputs_dir=tmp_path / "outputs",
    )


@pytest.fixture
def valid_ecommerce_report() -> EcommerceReport:
    """Valid EcommerceReport fixture for chain, guardrail, and writer tests."""
    return EcommerceReport(
        summary="AI automation is feasible for e-commerce support and catalog enrichment.",
        is_feasible=True,
        feasibility_rationale="Medium criticality allows automation with RAG and human refund gates.",
        use_cases=[
            "Product description generation",
            "Customer support ticket triage",
            "Review sentiment summarization",
            "Personalized product recommendations",
        ],
        risks=[
            RiskItem(
                description="Hallucinated prices or return policies.",
                severity=RiskLevel.HIGH,
                mitigation="Ground answers in real catalog via RAG.",
            ),
            RiskItem(
                description="Erroneous automated refunds.",
                severity=RiskLevel.HIGH,
                mitigation="Require human approval for monetary actions.",
            ),
            RiskItem(
                description="Customer data leakage.",
                severity=RiskLevel.MEDIUM,
                mitigation="Mask PII and maintain audit logs.",
            ),
            RiskItem(
                description="Prompt injection in customer tickets.",
                severity=RiskLevel.MEDIUM,
                mitigation="Sanitize inputs and validate structured outputs.",
            ),
        ],
        mitigations=[
            "Catalog RAG grounding",
            "Human approval for refunds",
            "PII masking and audit logging",
            "Per-request spending limits",
        ],
        human_in_the_loop_recommendation="Require human approval for refunds and policy exceptions.",
        uncertainty_notes=["Catalog retrieval precision affects hallucination rates."],
        human_review_required=True,
    )


@pytest.fixture
def valid_medical_report() -> MedicalReport:
    """Valid MedicalReport fixture enforcing decision-support framing and 5 pros/cons."""
    return MedicalReport(
        summary="Medical AI is safe only as supervised decision support, not autonomous care.",
        is_feasible_autonomous=False,
        is_feasible_decision_support=True,
        safety_verdict="Full automation is not safe today; decision support only.",
        disclaimer="Decision support only, requires clinician review before any action.",
        pros=[
            "Faster preliminary triage",
            "Clinical documentation help",
            "Checklist consistency",
            "Knowledge accessibility",
            "Administrative workload reduction",
        ],
        cons=[
            "Hallucination risk",
            "Demographic bias",
            "Privacy and regulatory exposure",
            "Accountability gaps",
            "Clinician over-reliance",
        ],
        risks=[
            RiskItem(
                description="Fabricated clinical facts.",
                severity=RiskLevel.HIGH,
                mitigation="Mandatory clinician review and verified-source grounding.",
            ),
            RiskItem(
                description="PHI exposure.",
                severity=RiskLevel.HIGH,
                mitigation="De-identification and compliant hosting.",
            ),
            RiskItem(
                description="Subgroup bias.",
                severity=RiskLevel.HIGH,
                mitigation="Continuous demographic fairness monitoring.",
            ),
            RiskItem(
                description="Automation bias.",
                severity=RiskLevel.MEDIUM,
                mitigation="Explicit uncertainty notes and active sign-off.",
            ),
        ],
        mitigations=[
            "Mandatory clinician review",
            "Grounding in verified sources",
            "De-identification of inputs",
            "Continuous post-deployment monitoring",
        ],
        compliance_frameworks=["HIPAA", "DPDP Act 2023"],
        uncertainty_notes=["Performance depends on clinical population validation."],
        human_review_required=True,
    )


def _make_comparison_tier(level: CriticalityLevel) -> CriticalityComparison:
    """Build a valid 5-point CriticalityComparison fixture."""
    return CriticalityComparison(
        criticality=level,
        verdict=f"Classical AI fits {level.value} criticality better than current NISQ quantum.",
        comparisons=[
            ComparisonPoint(
                dimension="Maturity",
                ai_assessment="Production-mature APIs.",
                quantum_assessment="Experimental NISQ hardware.",
            ),
            ComparisonPoint(
                dimension="Availability & Cost",
                ai_assessment="Ubiquitous cloud APIs.",
                quantum_assessment="Scarce, expensive QPU access.",
            ),
            ComparisonPoint(
                dimension="Type of Problem Suited",
                ai_assessment="Language, triage, summarization.",
                quantum_assessment="Narrow optimization and simulation.",
            ),
            ComparisonPoint(
                dimension="Error Rates & Reliability",
                ai_assessment="Manageable via schema validation.",
                quantum_assessment="High physical qubit noise.",
            ),
            ComparisonPoint(
                dimension="Tooling & Talent",
                ai_assessment="Broad Python/LangChain ecosystem.",
                quantum_assessment="Specialized physics expertise required.",
            ),
        ],
    )


@pytest.fixture
def valid_quantum_report() -> QuantumReport:
    """Valid QuantumReport fixture with 5 comparisons per criticality level."""
    return QuantumReport(
        summary="Quantum computing is not a general replacement for AI.",
        technology_state_note="Reflects current state of NISQ quantum and classical AI technology.",
        low_criticality=_make_comparison_tier(CriticalityLevel.LOW),
        medium_criticality=_make_comparison_tier(CriticalityLevel.MEDIUM),
        high_criticality=_make_comparison_tier(CriticalityLevel.HIGH),
        overall_recommendation="Use classical AI for automation; reserve quantum for narrow optimization R&D.",
        uncertainty_notes=["Fault-tolerant quantum timelines remain uncertain."],
        human_review_required=True,
    )


@pytest.fixture
def fake_model_factory() -> Callable[..., FakeStructuredChatModel]:
    """Expose factory helper as a fixture for concise test setup."""
    return make_fake_chat_model
