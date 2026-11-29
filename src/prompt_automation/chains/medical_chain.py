"""Task 2 LCEL chain: Medical AI automation evaluation."""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel

from prompt_automation.chains.base import DEFAULT_SCENARIOS, run_task_chain
from prompt_automation.config import Settings
from prompt_automation.prompts.medical import MEDICAL_PROMPT, MEDICAL_PROMPT_V1
from prompt_automation.schemas.medical import MedicalReport


def run(
    user_input: str | None,
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    logger: logging.Logger | None = None,
) -> MedicalReport:
    """Execute the medical automation safety and feasibility chain.

    Args:
        user_input: Scenario text to evaluate, or ``None`` for the default scenario.
        settings: Validated application settings.
        llm: Optional injected primary chat model.
        fallback_llm: Optional injected fallback chat model.
        logger: Optional logger instance.

    Returns:
        Validated ``MedicalReport`` instance.
    """
    scenario = user_input if user_input is not None else DEFAULT_SCENARIOS["medical"]
    return run_task_chain(
        task_name="medical",
        prompt_version=MEDICAL_PROMPT_V1,
        prompt=MEDICAL_PROMPT,
        schema=MedicalReport,
        user_input=scenario,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
        logger=logger,
    )
