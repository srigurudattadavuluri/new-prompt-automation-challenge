"""Task 2 LCEL chain: Medical AI automation evaluation."""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel

from prompt_automation.chains.base import (
    DEFAULT_SCENARIOS,
    BatchResult,
    ChainRegistry,
    arun_batch,
    arun_task_chain,
    run_task_chain,
)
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
    registry: ChainRegistry | None = None,
) -> MedicalReport:
    """Execute the medical automation safety and feasibility chain synchronously."""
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
        registry=registry,
    )


async def arun(
    user_input: str | None,
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    logger: logging.Logger | None = None,
    registry: ChainRegistry | None = None,
) -> MedicalReport:
    """Execute the medical automation safety and feasibility chain asynchronously."""
    scenario = user_input if user_input is not None else DEFAULT_SCENARIOS["medical"]
    return await arun_task_chain(
        task_name="medical",
        prompt_version=MEDICAL_PROMPT_V1,
        prompt=MEDICAL_PROMPT,
        schema=MedicalReport,
        user_input=scenario,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
        logger=logger,
        registry=registry,
    )


async def arun_many(
    scenarios: list[str],
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    logger: logging.Logger | None = None,
    registry: ChainRegistry | None = None,
) -> BatchResult[MedicalReport]:
    """Execute multiple medical scenarios concurrently via ``.abatch()``."""
    return await arun_batch(
        task_name="medical",
        prompt_version=MEDICAL_PROMPT_V1,
        prompt=MEDICAL_PROMPT,
        schema=MedicalReport,
        user_inputs=scenarios,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
        logger=logger,
        registry=registry,
    )
