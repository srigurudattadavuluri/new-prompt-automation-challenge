"""LCEL chains for e-commerce, medical, and quantum automation reports."""

from prompt_automation.chains.base import (
    DEFAULT_SCENARIOS,
    TaskName,
    build_structured_chain,
    run_batch,
    run_task_chain,
)
from prompt_automation.chains.ecommerce_chain import run as run_ecommerce
from prompt_automation.chains.medical_chain import run as run_medical
from prompt_automation.chains.quantum_chain import run as run_quantum

__all__ = [
    "DEFAULT_SCENARIOS",
    "TaskName",
    "build_structured_chain",
    "run_batch",
    "run_ecommerce",
    "run_medical",
    "run_quantum",
    "run_task_chain",
]
