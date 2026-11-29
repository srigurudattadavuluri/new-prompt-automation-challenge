# Scoring Map

This document maps each evaluation criterion directly to the files, classes, and functions that implement and verify it.

## 1. Coding Style

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Strict type hints (`mypy --strict`) | All modules under `src/prompt_automation/`, configured in `pyproject.toml` (`[tool.mypy]`) |
| Google-style docstrings on public modules, classes, functions | `config.py`, `exceptions.py`, `llm/factory.py`, `chains/base.py`, `security/*.py`, `services/report_writer.py` |
| PEP 8 formatting & lint rules | `pyproject.toml` (`[tool.ruff]`, `[tool.black]`), enforced in `.github/workflows/ci.yml` |
| Single-responsibility functions (~<= 40 lines), no duplication | Shared chain pipeline in `chains/base.py` (`build_structured_chain`, `run_task_chain`, `run_batch`); thin wrappers in `ecommerce_chain.py`, `medical_chain.py`, `quantum_chain.py` |
| No magic numbers; no `print()` outside CLI | Constants & bounds in `config.py` (`Settings`); structured logging in `logging_config.py`; Rich console output isolated to `cli.py` |

## 2. Error Handling

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Custom exception hierarchy | `exceptions.py`: `PromptAutomationError`, `ConfigurationError`, `InputValidationError`, `LLMInvocationError`, `OutputParsingError`, `GuardrailViolationError`, `ReportWriteError` |
| Explicit cause preservation (`raise ... from err`) | `config.py:load_settings`, `llm/factory.py:create_chat_model`, `chains/base.py:_unwrap_structured_output`, `chains/base.py:run_task_chain`, `services/report_writer.py:write_report` |
| Specific failure modes handled | Missing/bad key (`config.py`, `chains/base.py:_classify_execution_error`), network/timeout/429 (`utils/retry.py:is_transient_error`, `chains/base.py`), safety block/empty (`chains/base.py:_check_raw_response`), malformed JSON/schema (`chains/base.py:_unwrap_structured_output`), file write error (`services/report_writer.py:write_report`) |
| Bounded retries on transient errors only | `utils/retry.py:is_transient_error`, `chains/base.py:build_structured_chain` |
| Graceful CLI exit codes without stack traces | `cli.py:main`, `cli.py:_map_exit_code` |
| Verified by unit tests | `tests/test_config.py`, `tests/test_error_handling.py`, `tests/test_cli.py` |

## 3. Correct LangChain API Usage

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Current non-deprecated APIs (`ChatGoogleGenerativeAI`, `ChatPromptTemplate`, LCEL `\|`) | `llm/factory.py:create_chat_model`, `prompts/*.py`, `chains/base.py:build_structured_chain` |
| Native structured output (`method="json_schema"`, `include_raw=True`) | `chains/base.py:build_structured_chain`, `chains/base.py:_unwrap_structured_output` |
| Resilience (`.with_retry()`, `.with_fallbacks()`) | `chains/base.py:build_structured_chain` |
| Concurrency-limited `.batch()` & `RunnableConfig` metadata/tags | `chains/base.py:run_task_chain`, `chains/base.py:run_batch` |
| `GOOGLE_API_KEY` read from environment, not passed in code | `config.py:load_settings`, `llm/factory.py:create_chat_model` |
| Pinned versions & `google-genai` SDK note | `requirements.txt`, `pyproject.toml`, `README.md` |

## 4. Secure Coding

| Requirement | Evidence (File & Symbol) |
| --- | --- |
| Zero hardcoded secrets; `SecretStr` + `.env.example` + `.gitignore` | `config.py:Settings`, `.env.example`, `.gitignore`, `logging_config.py:SecretRedactingFilter` |
| Input sanitization & prompt-injection defense | `security/sanitizer.py:sanitize_input`, `prompts/*.py` (`<user_input>` isolation) |
| Post-parse output guardrails (medical safety, PII, secrets) | `security/guardrails.py:validate_output` |
| Path-traversal-safe report writing | `services/report_writer.py:_resolve_safe_stem`, `services/report_writer.py:_validate_target_path` |
| Dependency & SAST hygiene | `.github/workflows/ci.yml` (`bandit`, `pip-audit`), `.pre-commit-config.yaml` (`detect-secrets`) |
| Privacy & least-privilege cost caps | `config.py` (`request_timeout`, `max_output_tokens`, `max_retries`), `SECURITY.md` |
