# Architecture

## End-to-End Data Flow

```text
CLI (cli.py / __main__.py)
  │
  ▼
Configuration (config.py: pydantic-settings + SecretStr)
  │
  ▼
Input Sanitizer (security/sanitizer.py: length cap, control-char strip, injection check)
  │
  ▼
Versioned Prompt Template (prompts/*.py: ChatPromptTemplate, system/human separation)
  │
  ▼
LLM Factory & LCEL Chain (llm/factory.py + chains/base.py)
  │   ├─ ChatGoogleGenerativeAI (google-genai SDK)
  │   ├─ .with_structured_output(Schema, method="json_schema", include_raw=True)
  │   ├─ .with_retry(...) for transient 429 / timeout / network errors
  │   └─ .with_fallbacks(...) to alternate model (FALLBACK_MODEL_NAME)
  │
  ▼
Structured Unwrap & Pydantic Validation (schemas/*.py)
  │
  ▼
Output Guardrails (security/guardrails.py: secrets, PII, medical safety)
  │
  ▼
Safe Report Writer (services/report_writer.py: pathlib fixed outputs/ dir -> JSON + MD)
```

## Key Design Decisions

| Component | Decision | Rationale |
| --- | --- | --- |
| Configuration (`config.py`) | `pydantic-settings` with `SecretStr` and placeholder rejection | Fails fast on missing/placeholder `GOOGLE_API_KEY`; prevents accidental key leakage in `repr()` or logs. |
| LLM Factory (`llm/factory.py`) | Single factory reading `GOOGLE_API_KEY` from `os.environ` | Eliminates duplicated client setup across chains and follows LangChain's recommended credential pattern for `langchain-google-genai>=4.0.0`. |
| LCEL Composition (`chains/base.py`) | `prompt \| resilient_llm \| extractor` with `include_raw=True` | Separates safety-block/empty-response detection from schema parse errors while supporting `.with_retry()`, `.with_fallbacks()`, `.batch()`, and `RunnableConfig` tags/metadata. |
| Schemas (`schemas/*.py`) | Strict Pydantic v2 models (`min_length`/`max_length`, `Enum`, non-empty validators) | Enforces exact item counts (e.g., 5 pros/cons, 5 quantum comparisons per tier) at validation time rather than trusting free-form text. |
| Security Split (`security/`) | Pre-LLM `sanitizer.py` + post-LLM `guardrails.py` | Treats both user inputs and LLM outputs as untrusted boundaries (defense in depth). |
| Error Hierarchy (`exceptions.py`) | Six domain-specific subclasses of `PromptAutomationError` | Enables targeted catching, preserves root causes (`raise ... from err`), and maps cleanly to CLI exit codes without stack traces. |
| Output Writer (`services/report_writer.py`) | Fixed `outputs/` directory with stem allowlist and `.resolve()` check | Eliminates path-traversal risk and writes deterministic JSON + Markdown reports. |
