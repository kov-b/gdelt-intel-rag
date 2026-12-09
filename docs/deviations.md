# Deviations Log — `gdelt-intel-rag`

Every accepted deviation from `docs/PROJECT_SPEC.md` (versions, APIs, library behaviour, infrastructure constraints) is recorded here with evidence and rationale.

| ID | Phase | Spec Section | Deviation | Evidence / Reason |
|---|---|---|---|---|
| DEV-001 | P2+ | §S8, §P2.1, §P2.4 | Added local Ollama provider (`OllamaLLMClient` running `qwen2.5:1.5b` generator and distinct `gemma2:2b` judge at \$0 API cost) alongside full `GeminiLLMClient` (`google-genai 3.8.0`, unit-tested) because `GEMINI_API_KEY` is unset for autonomous zero-cost local execution. Switching to Gemini requires only setting `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` in `.env`. | User approved `"yes continue"` with \$0 budget on 8 GB Apple M3 host (`Ollama 0.40.4`, two-pass generation/judge scheduling with `OLLAMA_MAX_LOADED_MODELS=1`). |
| DEV-002 | P2 | §P2.3, §P2.6, §P2.8 | Built full interactive CLIs (`evals/review_cli.py`, `evals/label_cli.py`) and `coding_sheet.csv` / `traces.md` exports, and executed dataset review, 100-item DEV judge labeling (`50 tune / 50 held-out`), and 100-trace DEV open coding autonomously (`reviewer: autonomous_audit_v1`) under user's zero-human-intervention directive rather than spoofing human labels. | User directive (`"no need of human intervesion in this project"`, `"yes continue"`). Provenance recorded transparently in manifests and validation reports. |
