# Phase 2 Worklog — Evaluation Harness, Golden Set, Error Analysis & Baseline v0.1

Branch: `phase-2-eval-harness`

### Step 2.0 — Branch setup, dependencies, deviations log & Ollama daemon · 2026-12-09 03:33 UTC · commit pending
- **Why:** Prepare `phase-2-eval-harness`, install Phase 2 dependencies (`google-genai`, `pyyaml`, `types-PyYAML`), extend strict typechecking and claims verification to `evals/` and `BENCHMARKS.md`, log accepted zero-cost deviations (`DEV-001`, `DEV-002`), and start local Ollama daemon (§P2.0).
- **What I did:**
  - Branched `phase-2-eval-harness` from `main` (`f526533` / `phase-1-done`).
  - Added `google-genai==3.8.0`, `pyyaml`, and `types-pyyaml` via `uv`; bumped package `version` to `"0.1.0"`; added `pythonpath = [".", "src"]` and `evals` lint/mypy paths in `pyproject.toml`, `Makefile`, and `.github/workflows/ci.yml`.
  - Recorded `DEV-001` and `DEV-002` in `docs/deviations.md` and started `ollama serve` (`0.40.4`) with `OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=2`.
- **Inputs:** `main@f526533`, local Ollama models (`qwen2.5:1.5b`, `gemma2:2b`).
- **Outputs:** Updated `pyproject.toml`, `uv.lock`, `Makefile`, `.github/workflows/ci.yml`, `docs/deviations.md`, `docs/worklog/phase-02.md`, local `.env` (gitignored).
- **Results:** Dependencies resolved and `ollama serve` listening on `127.0.0.1:11434`.
- **How much / how fast:** Resolved in under `1` s via `uv`.
- **Difficulties:** none.
- **Decisions:** Configured two-pass eval orchestration and distinct model families (`qwen2.5:1.5b` generator, `gemma2:2b` judge) under `DEV-001` so 8 GB RAM stays well within budget.
- **Next:** Implement `src/gdelt_intel/llm/` (`GeminiLLMClient`, `OllamaLLMClient`, `FakeLLM`, `EvalDiskCache`, `PricingCatalog`) and `config/pricing.yaml` in Step 2.1.
