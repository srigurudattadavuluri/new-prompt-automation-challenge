# Architecture

## End-to-End Data Flow

```text
CLI (cli.py / __main__.py: async gather, --input-file batch, Rich progress)
  │
  ▼
Configuration (config.py: pydantic-settings + SecretStr, no global .env export)
  │
  ▼
Input Sanitizer (security/sanitizer.py: length cap, delimiter escape, injection filter)
  │
  ▼
ChainRegistry (chains/base.py: reusable ChatGoogleGenerativeAI + compiled LCEL chains)
  │   ├─ InMemoryCache (langchain_core.caches)
  │   ├─ Single retry layer (.with_retry() only; client max_retries=0)
  │   ├─ Typed SDK error classification (auth / daily_quota / rate_limit / transient)
  │   ├─ .with_fallbacks() to alternate model + actual model provenance tracking
  │   └─ Bounded repair re-ask on schema/guardrail failure + overall_timeout
  │
  ▼
Structured Unwrap & Pydantic Validation (schemas/*.py + RunMetadata)
  │
  ▼
Output Guardrails (security/guardrails.py: secrets, Luhn cards, PII, medical safety)
  │
  ▼
Atomic Report Writer (services/report_writer.py: temp file + os.replace -> JSON + MD)
```

## Key Design Decisions

| Component | Decision | Rationale |
| --- | --- | --- |
| Configuration (`config.py`) | `pydantic-settings` with `SecretStr`, per-task token caps, `thinking_level`, and `overall_timeout` | Avoids global `.env` pollution, fails fast on missing/placeholder keys, and caps worst-case cost and latency. |
| LLM Factory (`llm/factory.py`) | `max_retries=0` on client + `thinking_config` (`thinking_level`) + `InMemoryCache` | Prevents double retry multiplication (SDK × LangChain), optimizes latency for Gemini 3.x, and deduplicates repeated prompts. |
| Chain Registry & Async (`chains/base.py`) | Reusable `ChainRegistry`, `arun_task_chain` (`ainvoke`), `arun_batch` (`asyncio.Semaphore`), bounded repair re-ask | Eliminates per-call client rebuild overhead, executes `--task all` concurrently, recovers from occasional list-count misses, and isolates batch failures. |
| Provenance & Metrics (`chains/base.py`, `schemas/common.py`) | `_ExecutionMetricsCallback` + `RunMetadata` re-validated via `model_validate` | Accumulates tokens across retries/repairs, records the actual responding model (detecting fallbacks/reroutes), and never skips validators. |
| Typed Error Handling (`utils/retry.py`) | Inspect `google.genai.errors.APIError.code/status` + `httpx` exceptions | Prevents false positives like `"4012 tokens"` matching `"401"` and fails fast on depleted daily quotas instead of sleeping. |
| Atomic Persistence (`services/report_writer.py`) | Same-directory `NamedTemporaryFile` + `os.replace` + fixed task stems | Prevents partial/mismatched JSON+Markdown pairs and blocks path traversal. |
