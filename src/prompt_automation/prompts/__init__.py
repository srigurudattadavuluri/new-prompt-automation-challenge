"""Versioned ChatPromptTemplate definitions for all evaluation tasks."""

from prompt_automation.prompts.ecommerce import ECOMMERCE_PROMPT, ECOMMERCE_PROMPT_V1
from prompt_automation.prompts.medical import MEDICAL_PROMPT, MEDICAL_PROMPT_V1
from prompt_automation.prompts.quantum import QUANTUM_PROMPT, QUANTUM_PROMPT_V1

__all__ = [
    "ECOMMERCE_PROMPT",
    "ECOMMERCE_PROMPT_V1",
    "MEDICAL_PROMPT",
    "MEDICAL_PROMPT_V1",
    "QUANTUM_PROMPT",
    "QUANTUM_PROMPT_V1",
]
