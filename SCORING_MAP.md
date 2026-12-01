# Scoring Map

This document maps each evaluation criterion directly to the files, classes, and functions that implement and verify it.

## 1. Coding Style & Completion

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Strict type hints (`mypy --strict`) + `py.typed` | All modules under `src/prompt_automation/`, `py.typed`, `[tool.mypy]` in `pyproject.toml` |
| Google-style docstrings on public modules, classes, functions | `config.py`, `exceptions.py`, `llm/factory.py`, `chains/base.py`, `security/*.py`, `services/report_writer.py` |
| PEP 8 formatting & lint rules (aligned pre-commit + dev pins) | `pyproject.toml`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml` (Python 3.11 & 3.12 matrix) |
| Zero dead/unwired exports | `ProsCons` inherited by `MedicalReport`; `TransientLLMError` & `compute_backoff_delay` wired in `retry.py`/`chains/base.py`; `arun_batch` wired in `cli.py --input-file` |
| Rich CLI ergonomics & clean handling | `cli.py`: `--task`, `--input`, `--input-file`, `--output-dir`, `--format`, `--model`, `--skip-existing`, `--verbose`, `--version`, Rich spinner |

## 2. Error Handling

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Custom exception hierarchy + last-resort CLI catch | `exceptions.py`; `cli.py:main` (`PromptAutomationError` + `Exception` fallback) |
| Typed SDK error & daily quota classification | `utils/retry.py:classify_provider_error` (`genai_errors.APIError`, `httpx`, word-boundary fallback) |
| Bounded schema/guardrail repair re-ask | `chains/base.py:_invoke_with_repair`, `chains/base.py:_ainvoke_with_repair` |
| Actual model provenance & fallback logging | `chains/base.py:_ExecutionMetricsCallback`, `_resolve_provenance`, `status="fallback"` event |
| Partial-failure isolation in batch & `--task all` | `chains/base.py:run_batch`, `arun_batch`, `cli.py:_execute_tasks_async` |
| Atomic file writes & re-validated metadata | `services/report_writer.py:_atomic_write_text`; `chains/base.py:_finalize_report` (`model_validate`) |

## 3. Performance

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Async concurrency for `--task all` & `--input-file` | `cli.py:_execute_tasks_async` (`asyncio.gather`), `chains/base.py:arun_task_chain`, `arun_batch` |
| Reusable clients & compiled LCEL chains | `chains/base.py:ChainRegistry` |
| Single retry layer + overall time budget | `llm/factory.py:create_chat_model` (`max_retries=0`), `chains/base.py:_ainvoke_with_repair` (`overall_timeout`) |
| LLM & disk output caching | `llm/factory.py:configure_llm_cache` (`InMemoryCache`), `cli.py:--skip-existing` |
| Per-task token caps & `thinking_config` | `config.py:Settings.max_tokens_for_task`, `llm/factory.py:create_chat_model` |
| Accumulated token & latency tracking | `chains/base.py:_ExecutionMetricsCallback`, `schemas/common.py:RunMetadata` |
| Linear-time Luhn card check (no catastrophic regex) | `security/guardrails.py:_CARD_CANDIDATE_PATTERN`, `_passes_luhn` |

## 4. Secure Coding

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Zero hardcoded secrets; isolated `.env` read | `config.py:load_settings`, `SecretStr`, `logging_config.py:SecretRedactingFilter` |
| Delimiter breakout neutralization + injection filter | `security/sanitizer.py:_neutralize_delimiters`, `sanitize_input` |
| Tightened clinical guardrails & PII blocking | `security/guardrails.py:_check_medical_safety`, `_check_secrets_and_pii` |
| Secret scanning & SAST in CI | `.github/workflows/ci.yml` (`bandit`, `detect-secrets`, `pip-audit`) |
