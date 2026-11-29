"""Task 1 LCEL chain: E-commerce AI automation evaluation."""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel

from prompt_automation.chains.base import DEFAULT_SCENARIOS, run_task_chain
from prompt_automation.config import Settings
from prompt_automation.prompts.ecommerce import ECOMMERCE_PROMPT, ECOMMERCE_PROMPT_V1
from prompt_automation.schemas.ecommerce import EcommerceReport


def run(
    user_input: str | None,
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    logger: logging.Logger | None = None,
) -> EcommerceReport:
    """Execute the e-commerce automation feasibility chain.

    Args:
        user_input: Scenario text to evaluate, or ``None`` for the default scenario.
        settings: Validated application settings.
        llm: Optional injected primary chat model.
        fallback_llm: Optional injected fallback chat model.
        logger: Optional logger instance.

    Returns:
        Validated ``EcommerceReport`` instance.
    """
    scenario = user_input if user_input is not None else DEFAULT_SCENARIOS["ecommerce"]
    return run_task_chain(
        task_name="ecommerce",
        prompt_version=ECOMMERCE_PROMPT_V1,
        prompt=ECOMMERCE_PROMPT,
        schema=EcommerceReport,
        user_input=scenario,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
        logger=logger,
    )
