"""Optional live Gemini integration test exercising native json_schema output.

Skipped automatically when GOOGLE_API_KEY is not present in the environment.
"""

from __future__ import annotations

import os

import pytest

from prompt_automation.chains import run_ecommerce
from prompt_automation.config import load_settings
from prompt_automation.schemas.ecommerce import EcommerceReport

_HAS_LIVE_KEY = bool(
    os.environ.get("GOOGLE_API_KEY")
    and os.environ.get("GOOGLE_API_KEY") != "your_key_here"
)


@pytest.mark.live
@pytest.mark.skipif(not _HAS_LIVE_KEY, reason="GOOGLE_API_KEY not set")
def test_live_gemini_ecommerce_structured_output() -> None:
    """Verify real Gemini native json_schema structured output end-to-end."""
    settings = load_settings()
    report = run_ecommerce(
        "Assess automating customer return eligibility triage for an apparel store.",
        settings,
    )
    assert isinstance(report, EcommerceReport)
    assert report.is_feasible is True
    assert report.run_metadata is not None
    assert (report.run_metadata.latency_ms or 0.0) > 0.0
