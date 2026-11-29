# Prompt Automation Challenge

![CI](https://img.shields.io/badge/CI-ruff%20%7C%20black%20%7C%20mypy%20%7C%20bandit%20%7C%20pytest-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

A modular, type-safe Python package and CLI that runs a unified LangChain + Gemini structured-output pipeline across three AI and computing feasibility assessments, producing validated **JSON** and **Markdown** reports.

## Problem Statement

Organizations evaluating AI and emerging compute automation need reproducible, schema-enforced assessments rather than brittle, unvalidated LLM prose. This repository separates prompt design, Pydantic schemas, LLM client construction, security boundaries, LCEL orchestration, and safe report persistence so every run is testable, auditable, and resilient to transient failures.

## The Three Tasks

| Task | Criticality | Output Files | Focus |
| --- | --- | --- | --- |
| **1. E-Commerce Automation** | `medium` | [outputs/task1_ecommerce.md](outputs/task1_ecommerce.md) / [JSON](outputs/task1_ecommerce.json) | Feasibility, concrete workflows, operational/security risks, RAG & human-in-the-loop mitigations. |
| **2. Medical AI Automation** | `high` | [outputs/task2_medical.md](outputs/task2_medical.md) / [JSON](outputs/task2_medical.json) | Strictly supervised clinical decision support (never autonomous), exactly 5 pros & 5 cons, clinical safety guardrails, HIPAA & DPDP Act 2023 compliance. |
| **3. Quantum vs. AI** | `high` (multi-tier) | [outputs/task3_quantum.md](outputs/task3_quantum.md) / [JSON](outputs/task3_quantum.json) | Candid current-state comparison across `low`, `medium`, and `high` criticality tiers (5 axes each) contrasting classical AI with NISQ-era quantum hardware. |

Browse all generated sample reports in [`outputs/`](outputs/).

## Model Choice & SDK Notes

- **Primary model (`MODEL_NAME=gemini-2.5-flash`):** Low latency and strong native JSON schema adherence for structured feasibility analysis at bounded token cost.
- **Fallback model (`FALLBACK_MODEL_NAME=gemini-2.5-flash-lite`):** Lower-cost alternate model triggered automatically via LangChain `.with_fallbacks()` if primary retries are exhausted.
- **No hardcoded model IDs:** Model identifiers live in `Settings` (`.env`) because Gemini model IDs evolve frequently.
- **Modern Google GenAI SDK:** Uses `langchain-google-genai==4.5.3` (v4.0.0+ uses Google's consolidated `google-genai==3.6.1` SDK instead of legacy `google-ai-generativelanguage`) with native `method="json_schema"` structured outputs.

### Pinned Runtime Versions Tested

- `langchain==1.5.2`
- `langchain-core==1.8.5`
- `langchain-google-genai==4.5.3`
- `google-genai==3.6.1`
- `pydantic==2.14.4`
- `pydantic-settings==2.16.3`
- `python-dotenv==1.2.4`
- `rich==15.0.0`

## Quick Setup (Under 5 Commands)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate  |  Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt && pip install --no-deps -e .
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your_gemini_api_key>
```

For development tooling (`pytest`, `ruff`, `black`, `mypy`, `bandit`, `pip-audit`):

```bash
pip install -r requirements-dev.txt
```

## Usage Examples

```bash
# Run all three evaluation pipelines and write JSON + Markdown to outputs/
python -m prompt_automation --task all

# Run a single task
python -m prompt_automation --task ecommerce
python -m prompt_automation --task medical
python -m prompt_automation --task quantum

# Provide a custom scenario (sanitized and validated before prompting)
python -m prompt_automation --task ecommerce --input "Automate order-status chat triage and return eligibility checks."
```

## Architecture Overview

```text
CLI (cli.py) ─▶ Config (SecretStr) ─▶ Sanitizer ─▶ ChatPromptTemplate
                                                          │
   Report Writer (JSON+MD) ◀─ Guardrails ◀─ Pydantic ◀────┴─ ChatGoogleGenerativeAI
     (fixed outputs/ dir)     (PII/Med)     Schema          (with_retry + with_fallbacks)
```

See [ARCHITECTURE.md](ARCHITECTURE.md), [SECURITY.md](SECURITY.md), [SCORING_MAP.md](SCORING_MAP.md), and [docs/prompt_design_notes.md](docs/prompt_design_notes.md) for deeper details.

## Verification & Quality Results

All checks pass locally with mocked LangChain chat models (zero real API calls needed for tests):

| Check | Command | Result |
| --- | --- | --- |
| **Tests & Coverage** | `pytest` | **50 passed**, **94% coverage** |
| **Linter** | `ruff check src tests` | **All checks passed** |
| **Formatter** | `black --check src tests` | **37 files unchanged** |
| **Type Check** | `mypy --strict src/prompt_automation` | **0 issues in 29 files** |
| **Security SAST** | `bandit -r src -c pyproject.toml` | **0 issues across 1,743 LOC** |
