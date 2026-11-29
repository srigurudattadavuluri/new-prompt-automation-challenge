# Prompt Design Notes

## Design Principles

1. **Prompts as Versioned Data (`src/prompt_automation/prompts/`)**
   - Each task prompt lives in its own module with a semantic version constant (`ECOMMERCE_PROMPT_V1`, `MEDICAL_PROMPT_V1`, `QUANTUM_PROMPT_V1`).
   - Keeping prompt text outside chain logic makes prompt updates reviewable and testable without touching LCEL orchestration code.

2. **System / Human Message Separation**
   - Every prompt uses `ChatPromptTemplate.from_messages([("system", ...), ("human", ...)])`.
   - User-supplied scenario text is bound strictly through `{user_input}` inside explicit `<user_input>` delimiters—never interpolated via f-strings.

3. **Explicit Role, Schema Alignment, and Uncertainty**
   - Each system message frames the model as an objective analyst assistant rather than an autonomous decision-maker.
   - Output instructions mirror the Pydantic schema constraints (for example, exact 5-item lists in `MedicalReport` and `CriticalityComparison`).
   - Prompts explicitly instruct the model to state uncertainty whenever hardware roadmaps, business policies, or clinical contexts are incomplete.

4. **Domain-Specific Clinical Safety (Task 2)**
   - The medical prompt enforces a mandatory `"decision support only, requires clinician review"` framing and explicitly prohibits dosage directives, prescriptions, or definitive diagnoses.
   - Prompts instruct the model to rely only on synthetic or public conceptual examples.

5. **Native Gemini Structured Output**
   - Chains pass `method="json_schema"` and `include_raw=True` to `with_structured_output()`, leveraging Gemini's native schema enforcement via the `google-genai` SDK (`langchain-google-genai>=4.0.0`) instead of brittle regex or manual JSON parsing.
