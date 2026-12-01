"""LCEL chains for e-commerce, medical, and quantum automation reports."""

from prompt_automation.chains.base import (
    DEFAULT_SCENARIOS,
    BatchFailure,
    BatchResult,
    ChainRegistry,
    TaskName,
    arun_batch,
    arun_task_chain,
    build_structured_chain,
    get_default_registry,
    run_batch,
    run_task_chain,
)
from prompt_automation.chains.ecommerce_chain import (
    arun as arun_ecommerce,
)
from prompt_automation.chains.ecommerce_chain import (
    arun_many as arun_ecommerce_batch,
)
from prompt_automation.chains.ecommerce_chain import (
    run as run_ecommerce,
)
from prompt_automation.chains.medical_chain import (
    arun as arun_medical,
)
from prompt_automation.chains.medical_chain import (
    arun_many as arun_medical_batch,
)
from prompt_automation.chains.medical_chain import (
    run as run_medical,
)
from prompt_automation.chains.quantum_chain import (
    arun as arun_quantum,
)
from prompt_automation.chains.quantum_chain import (
    arun_many as arun_quantum_batch,
)
from prompt_automation.chains.quantum_chain import (
    run as run_quantum,
)

__all__ = [
    "BatchFailure",
    "BatchResult",
    "ChainRegistry",
    "DEFAULT_SCENARIOS",
    "TaskName",
    "arun_batch",
    "arun_ecommerce",
    "arun_ecommerce_batch",
    "arun_medical",
    "arun_medical_batch",
    "arun_quantum",
    "arun_quantum_batch",
    "arun_task_chain",
    "build_structured_chain",
    "get_default_registry",
    "run_batch",
    "run_ecommerce",
    "run_medical",
    "run_quantum",
    "run_task_chain",
]
