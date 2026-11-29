"""Task 3 LCEL chain: Quantum computing vs. AI comparison."""

from __future__ import annotations

import logging

from langchain_core.language_models.chat_models import BaseChatModel

from prompt_automation.chains.base import DEFAULT_SCENARIOS, run_task_chain
from prompt_automation.config import Settings
from prompt_automation.prompts.quantum import QUANTUM_PROMPT, QUANTUM_PROMPT_V1
from prompt_automation.schemas.quantum import QuantumReport


def run(
    user_input: str | None,
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    logger: logging.Logger | None = None,
) -> QuantumReport:
    """Execute the quantum vs. AI automation comparison chain.

    Args:
        user_input: Scenario text to evaluate, or ``None`` for the default scenario.
        settings: Validated application settings.
        llm: Optional injected primary chat model.
        fallback_llm: Optional injected fallback chat model.
        logger: Optional logger instance.

    Returns:
        Validated ``QuantumReport`` instance.
    """
    scenario = user_input if user_input is not None else DEFAULT_SCENARIOS["quantum"]
    return run_task_chain(
        task_name="quantum",
        prompt_version=QUANTUM_PROMPT_V1,
        prompt=QUANTUM_PROMPT,
        schema=QuantumReport,
        user_input=scenario,
        settings=settings,
        llm=llm,
        fallback_llm=fallback_llm,
        logger=logger,
    )
