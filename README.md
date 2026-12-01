# Prompt Automation Challenge

[![CI](https://github.com/srigurudattadavuluri/new-prompt-automation-challenge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/srigurudattadavuluri/new-prompt-automation-challenge/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A modular, type-safe Python package and CLI that runs a unified LangChain + Gemini structured-output pipeline across three AI and computing feasibility assessments, producing atomically written, schema-validated **JSON** and **Markdown** reports.

## Problem Statement

Organizations evaluating AI and emerging compute automation need reproducible, schema-enforced assessments rather than brittle, unvalidated LLM prose. This repository separates prompt design, Pydantic schemas, LLM client construction, security boundaries, LCEL orchestration, and atomic report persistence so every run is testable, auditable, concurrent, and resilient to transient or schema failures.

## The Three Tasks

| Task | Criticality | Output Files | Focus |
| --- | --- | --- | --- |
| **1. E-Commerce Automation** | `medium` | [outputs/task1_ecommerce.md](outputs/task1_ecommerce.md) / [JSON](outputs/task1_ecommerce.json) | Feasibility, concrete workflows, operational/security risks, RAG & human-in-the-loop mitigations. |
| **2. Medical AI Automation** | `high` | [outputs/task2_medical.md](outputs/task2_medical.md) / [JSON](outputs/task2_medical.json) | Strictly supervised clinical decision support (never autonomous), exactly 5 pros & 5 cons, clinical safety guardrails, HIPAA & DPDP Act 2023 compliance. |
| **3. Quantum vs. AI** | `high` (multi-tier) | [outputs/task3_quantum.md](outputs/task3_quantum.md) / [JSON](outputs/task3_quantum.json) | Candid current-state comparison across `low`, `medium`, and `high` criticality tiers (5 axes each) contrasting classical AI with NISQ-era quantum hardware. |

> **Provenance Note on Checked-In Samples:** Every report includes `run_metadata` (`run_id`, `generated_at`, `latency_ms`, `token_usage`, `used_fallback`). The sample files in [`outputs/`](outputs/) carry `sample-*` run IDs generated offline from validated schemas so evaluators can inspect the output structure without an API key; running the CLI with a live `GOOGLE_API_KEY` populates live Gemini latency, token counts, and responding model IDs.

## Model Choice & Verification (December 2026)

- **Primary model (`MODEL_NAME=gemini-3.5-flash`):** Selected for strong native JSON schema adherence and low-latency reasoning.
- **Fallback model (`FALLBACK_MODEL_NAME=gemini-3.5-flash-lite`):** Lower-cost, high-throughput alternate triggered via LangChain `.with_fallbacks()` when primary retries or daily quotas are exhausted.
- **How model IDs were verified:** Checked against Google's Gemini API deprecation schedule as of **December 1, 2026**: `gemini-2.5-flash` reached its deprecation milestone on December 1, 2026, and automatically routes to `gemini-3.5-flash-lite`, replacing `thinking_budget` with `thinking_level`. `Settings` and `.env.example` therefore default to `gemini-3.5-flash` / `gemini-3.5-flash-lite` with `thinking_config={"thinking_level": "LOW"}` (while automatically mapping to `thinking_budget` only if a user overrides `--model` with a `2.5` model).
- **Actual model provenance:** Responses read `model_name` / `model_version` from provider response metadata so silent reroutes or fallbacks are accurately recorded in `model_used` and `run_metadata.used_fallback`.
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
# Run all three tasks concurrently (asyncio.gather + Rich progress spinner)
python -m prompt_automation --task all

# Skip tasks whose output files already exist (disk cache)
python -m prompt_automation --task all --skip-existing

# Run a single task with custom scenario, model override, and JSON-only output
python -m prompt_automation --task ecommerce \
  --input "Automate order-status chat triage and return eligibility checks." \
  --model gemini-3.5-flash-lite --format json --output-dir outputs

# Run a batch of scenarios from a file concurrently via semaphore-bounded async batching
python -m prompt_automation --task medical --input-file scenarios.txt

# Check version or enable verbose diagnostics
python -m prompt_automation --version
python -m prompt_automation --task quantum --verbose
```

## Performance

- **Concurrent Async Execution:** `--task all` executes all three independent chains concurrently via `asyncio.gather` + `ainvoke` instead of sequentially. In a controlled 3-task benchmark with 200 ms simulated model latency per task, sequential execution took **638.2 ms** while concurrent async execution took **245.0 ms** (**2.61× speedup**).
- **Client & Chain Reuse:** `ChainRegistry` caches initialized `ChatGoogleGenerativeAI` clients and compiled LCEL chains per configuration signature instead of rebuilding clients on each invocation.
- **Single Retry Layer & Time Budget:** `create_chat_model()` sets `max_retries=0` on the SDK client so LangChain's `.with_retry()` owns bounded retries without multiplicative retry stacking, and `overall_timeout` caps end-to-end async wall-clock duration.
- **Caching:** LangChain's `InMemoryCache` deduplicates repeated prompts in-process, and `--skip-existing` avoids regenerating existing reports on disk.
- **Per-Task Token & Reasoning Tuning:** `Settings` defines per-task output token caps (`ecommerce=2048`, `medical=2560`, `quantum=3584`) and `THINKING_LEVEL=LOW`.
- **Full Cost Tracking:** `_ExecutionMetricsCallback` and raw-response metadata accumulate `input_tokens`, `output_tokens`, and `total_tokens` across retries, fallbacks, and repair attempts into `run_metadata.token_usage`.

## Architecture Overview

```text
CLI (async gather / --input-file batch / Rich spinner)
  │
  ▼
Config (SecretStr, no global .env export) ─▶ Sanitizer (length, delimiter escape, injection)
  │
  ▼
ChainRegistry (InMemoryCache + reusable clients + LCEL | + max_retries=0 on SDK)
  │   ├─ .with_retry() on typed transient SDK errors (fast-fail on auth & daily quota)
  │   ├─ .with_fallbacks() + actual model provenance tracking
  │   └─ Bounded schema/guardrail repair re-ask + overall_timeout
  │
  ▼
Guardrails (secrets, Luhn card check, PII, clinical safety) ─▶ Atomic Writer (temp + os.replace)
```

See [ARCHITECTURE.md](ARCHITECTURE.md), [SECURITY.md](SECURITY.md), [SCORING_MAP.md](SCORING_MAP.md), and [docs/prompt_design_notes.md](docs/prompt_design_notes.md) for deeper details.

## Verification & Quality Results

| Check | Command | Result |
| --- | --- | --- |
| **Unit Tests & Coverage** | `pytest` | **59 passed, 1 live-key test skipped**, **91% coverage** |
| **Live Integration Test** | `GOOGLE_API_KEY=... pytest -m live` | Exercises real `ChatGoogleGenerativeAI` + `method="json_schema"` when key is present |
| **Linter** | `ruff check src tests` | **All checks passed** |
| **Formatter** | `black --check src tests` | **38 files unchanged** |
| **Type Check** | `mypy --strict src/prompt_automation` | **0 issues in 29 files** (`py.typed` included) |
| **Security SAST** | `bandit -r src -c pyproject.toml` | **0 issues across 2,976 LOC** |
