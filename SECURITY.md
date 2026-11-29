# Security Policy & Threat Model

## Threat Matrix & Controls

| Threat | Mitigation in Repository | Implementation Location |
| --- | --- | --- |
| **API Key / Secret Leakage** | `SecretStr` in `Settings`; placeholder key rejection; `GOOGLE_API_KEY` read via env var; `SecretRedactingFilter` on all log records; `.env` excluded in `.gitignore`; `detect-secrets` in `.pre-commit-config.yaml`. | `config.py`, `logging_config.py`, `.gitignore`, `.pre-commit-config.yaml` |
| **Prompt Injection** | Input length cap (`max_input_length`), zero-width & control-character stripping, compiled injection-pattern detection, `ChatPromptTemplate` system/human separation, `<user_input>` data delimiters, and explicit prompt instructions to ignore embedded commands. | `security/sanitizer.py`, `prompts/*.py` |
| **Unsafe or Hallucinated Medical Advice** | Mandatory `human_review_required=True` and `is_feasible_autonomous=False`; required `"decision support"` + clinician review disclaimer; regex blocking of dosage directives and definitive clinical diagnoses. | `security/guardrails.py`, `schemas/medical.py`, `prompts/medical.py` |
| **PII Exposure & Sensitive Logging** | Structured JSON logging records metadata only (`task`, `latency_ms`, `token_usage`, `model_name`) and never logs raw prompts or API keys. Output guardrails block SSN, credit-card, and email patterns. Medical prompts restrict scenarios to synthetic/public examples. | `logging_config.py`, `security/guardrails.py`, `prompts/medical.py` |
| **Untrusted LLM Output / Code Execution** | All model outputs are parsed natively via `json_schema` into strict Pydantic models; `eval()` and `exec()` are never used anywhere in the codebase. | `chains/base.py`, `schemas/*.py` |
| **Path Traversal & Arbitrary File Writes** | `report_writer.py` maps task names through a fixed `_TASK_FILENAMES` allowlist and verifies `.resolve()` stays strictly inside `outputs/`. No user-supplied filenames are accepted. | `services/report_writer.py`, `cli.py` |
| **Cost & Resource Exhaustion** | Every model call enforces `request_timeout`, `max_output_tokens`, bounded `max_retries`, `max_input_length`, and bounded `batch_max_concurrency`. | `config.py`, `llm/factory.py`, `chains/base.py` |
| **Dependency & Static Vulnerabilities** | Pinned versions in `requirements.txt` and `requirements-dev.txt`; `bandit`, `pip-audit`, `ruff`, and `mypy --strict` run in CI on every push. | `requirements.txt`, `.github/workflows/ci.yml`, `pyproject.toml` |

## Privacy & Medical Data Policy

- Never pass real patient records, Protected Health Information (PHI), or personally identifiable information (PII) into this pipeline.
- All medical evaluation scenarios and sample outputs use strictly synthetic, non-identifying conceptual workflows.
- Production deployments in healthcare must operate within HIPAA-compliant (US) and DPDP Act 2023-compliant (India) environments with full de-identification and audit controls.
