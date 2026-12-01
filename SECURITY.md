# Security Policy & Threat Model

## Threat Matrix & Controls

| Threat | Mitigation in Repository | Implementation Location |
| --- | --- | --- |
| **API Key / Secret Leakage** | `SecretStr` in `Settings`; placeholder key rejection; `.env` read once by `pydantic-settings` without exporting unrelated keys globally; `SecretRedactingFilter` on all log records; `.env` excluded in `.gitignore`; `detect-secrets` in `.pre-commit-config.yaml` and CI. | `config.py`, `logging_config.py`, `.gitignore`, `.pre-commit-config.yaml`, `.github/workflows/ci.yml` |
| **Prompt Injection & Delimiter Breakout** | Input length cap (`max_input_length`), zero-width & control-character stripping, literal `<user_input>` / `</user_input>` tag neutralization, compiled injection-pattern detection, `ChatPromptTemplate` system/human separation, and explicit system instructions to ignore embedded commands. | `security/sanitizer.py`, `prompts/*.py` |
| **Unsafe or Hallucinated Medical Advice** | Mandatory `human_review_required=True` and `is_feasible_autonomous=False`; required `"decision support"` + clinician review disclaimer; tightened clinical regexes blocking dosage directives and definitive diagnoses without false-positive matches on ordinary prose. | `security/guardrails.py`, `schemas/medical.py`, `prompts/medical.py` |
| **PII Exposure & ReDoS-Safe Scanning** | Structured JSON logging records metadata only (`task`, `latency_ms`, `token_usage`, `model_name`, `status`) and never logs raw prompts or API keys. Output guardrails block SSNs, Luhn-verified payment card numbers (linear-time bounded pattern), and real emails (downgrading RFC-2606 `@example.com` addresses to non-blocking warnings). | `logging_config.py`, `security/guardrails.py`, `prompts/medical.py` |
| **Untrusted LLM Output / Code Execution** | All model outputs are parsed natively via `json_schema` into strict Pydantic models; `model_validate()` re-runs after metadata enrichment; `eval()` and `exec()` are never used anywhere in the codebase. | `chains/base.py`, `schemas/*.py` |
| **Path Traversal & Atomic File Writes** | `report_writer.py` maps task names through a fixed `_TASK_FILENAMES` allowlist, validates target `.resolve()` parentage, and writes atomically via same-directory temporary files + `os.replace`. | `services/report_writer.py`, `cli.py` |
| **Cost & Latency Exhaustion** | Every model call enforces `request_timeout`, per-task `max_output_tokens`, `thinking_level`, bounded `max_retries` (with `max_retries=0` on the SDK client), bounded `max_repair_attempts`, `overall_timeout`, and bounded `batch_max_concurrency`. | `config.py`, `llm/factory.py`, `chains/base.py` |
| **Dependency & Static Vulnerabilities** | Pinned versions in `requirements.txt` and `requirements-dev.txt`; `bandit`, `detect-secrets`, `pip-audit`, `ruff`, and `mypy --strict` run in CI on Python 3.11 and 3.12; Dependabot enabled. | `requirements.txt`, `.github/workflows/ci.yml`, `.github/dependabot.yml` |

## Known Limitations of Regex Prompt-Injection Filtering

Regex-based injection detection in `security/sanitizer.py` is intentionally a fast, zero-latency pre-filter for common override phrases and chat-markup tokens. **It is not a complete defense on its own** and can be bypassed through paraphrasing, obfuscation, encoding, or non-English instructions. Accordingly, this repository treats prompt-injection defense as layered:

1. Pre-LLM sanitization and `<user_input>` / `</user_input>` delimiter neutralization (`security/sanitizer.py`).
2. Strict `SystemMessage` / `HumanMessage` template separation (`prompts/*.py`).
3. Native `json_schema` output structure enforcement (`schemas/*.py`).
4. Post-parse output guardrails (`security/guardrails.py`) and mandatory human review for high-criticality actions.

## Privacy & Medical Data Policy

- Never pass real patient records, Protected Health Information (PHI), or personally identifiable information (PII) into this pipeline.
- All medical evaluation scenarios and sample outputs use strictly synthetic, non-identifying conceptual workflows.
- Production healthcare deployments must operate within HIPAA-compliant (US) and DPDP Act 2023-compliant (India) environments with full de-identification and audit controls.
