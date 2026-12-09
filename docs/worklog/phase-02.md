# Phase 2 Worklog — Evaluation Harness, Golden Set, Error Analysis & Baseline v0.1

Branch: `phase-2-eval-harness`

### Step 2.0 — Branch setup, dependencies, deviations log & Ollama daemon · 2026-12-09 03:33 UTC · commit `c410216`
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

### Step 2.1 — LLM client abstraction, providers, pricing & disk cache · 2026-12-09 03:38 UTC · commit `e54bd7f`
- **Why:** Provide an async, retry-safe, pricing-aware `LLMClient` boundary supporting both Gemini (`google-genai 3.8.0`) and zero-cost local Ollama (`DEV-001`), plus deterministic `FakeLLM` for offline tests (§P2.1).
- **What I did:**
  - Created `config/pricing.yaml` citing `https://ai.google.dev/gemini-api/docs/pricing` (`2026-12-09`) for Gemini 2.x/2.5 models (`$0` entries for local Ollama & `FakeLLM`).
  - Implemented `src/gdelt_intel/llm/{base,pricing,cache,fake,gemini,ollama,factory,__init__}.py` and extended `Settings` with `ollama_base_url` and `eval_llm_cache_dir`.
  - Added `tests/unit/test_llm_layer.py` testing pricing math, disk cache hit/miss, `FakeLLM`, mocked `google-genai` 429 retry + structured output, `httpx.MockTransport` Ollama retries, and `build_llm_client`.
- **Inputs:** Installed `google-genai==3.8.0`, `pyyaml`, `httpx==0.28.1`, Pydantic v2.
- **Outputs:** `config/pricing.yaml`, `src/gdelt_intel/llm/*`, updated `src/gdelt_intel/config.py`, `tests/unit/test_llm_layer.py`.
- **Results:** `5` new unit tests in `test_llm_layer.py` + `4` tests in `test_config.py` (`9` passed in `0.93` s); `ruff` clean; `mypy --strict src evals` (`33` files) passed.
- **How much / how fast:** Offline unit tests ran in `0.93` s with `$0` network spend.
- **Difficulties:** Inspected `google.genai.types.HttpOptions` to verify `timeout` expects integer milliseconds rather than seconds.
- **Decisions:** Added native Ollama `/api/chat` JSON Schema `format` support with fence stripping and retry fallback so local `1.5B`/`2.6B` models work seamlessly alongside `GeminiLLMClient`.
- **Next:** Build ACL-predicated `dense_retrieve` (`retrieval/dense.py`) and naive baseline pipeline `v0.1` (`pipelines/naive.py`) in Step 2.2.

### Step 2.2 — ACL dense retriever & baseline v0.1 pipeline · 2026-12-09 03:43 UTC · commit `ce2e6dc`
- **Why:** Establish the naive single-shot dense RAG baseline (`v0.1`) with index-layer SQL ACL enforcement and PostgreSQL RLS backstop (`§P2.2`, `S2`, `S3`).
- **What I did:**
  - Implemented `src/gdelt_intel/retrieval/dense.py` (`RetrievedChunk`, `dense_retrieve` with zero-norm vector guard, `hnsw.ef_search`/`iterative_scan`, explicit ACL SQL predicate inside `tenant_tx`, and post-top-k join to `documents` for `untrusted_text`/`is_adversarial`).
  - Implemented `src/gdelt_intel/pipelines/naive.py` (`NaiveRAGPipeline`, `<document id="...">` wrapping, `[<uuid>]` citation extraction, abstention detection, per-stage latencies).
  - Added integration/security test `tests/integration/test_naive_pipeline.py` against `gdelt_rag_eval`.
- **Inputs:** `snap_20261209` in `gdelt_rag_eval`, `app_reader` role, deterministic `FakeLLM`.
- **Outputs:** `src/gdelt_intel/retrieval/{__init__,dense}.py`, `src/gdelt_intel/pipelines/{__init__,naive}.py`, `tests/integration/test_naive_pipeline.py`.
- **Results:** `test_dense_retrieve_acl_and_naive_pipeline_v01` passed (`1` passed in `1.19` s), confirming `0` unauthorized chunk leakage across `acme_corp`/`beta_bank` and accurate `[<uuid>]` citation / abstention detection.
- **How much / how fast:** Integration test with Postgres fixture setup/teardown ran in `1.19` s.
- **Difficulties:** none.
- **Decisions:** Separated top-`k` HNSW `chunks` scan inside a `WITH top_chunks AS (...)` CTE before joining `documents` for metadata attributes so HNSW index traversal remains unencumbered.
- **Next:** Implement evaluation schemas, deterministic span metrics, bootstrap/McNemar statistics, and binary judges in Step 2.4.

### Step 2.4 — Evaluation schemas, §M1 metrics, §S6 statistics & binary judges · 2026-12-09 03:49 UTC · commit `ea840b5`
- **Why:** Build pure, hand-tested evaluation metrics, paired bootstrap & exact McNemar significance testing, Wilson & zero-event confidence bounds, and versioned LLM judges before dataset construction and `v0.1` execution (`§P2.4`, `A2.2`).
- **What I did:**
  - Created `evals/schemas.py` (`GoldenItem`, `GoldenManifest`, redacted `PerQueryRecord`, `EvalRunReport`).
  - Implemented `evals/metrics.py` (`safe_cosine_similarity`, `span_char_coverage`, `is_chunk_span_relevant`, `recall_at_k`, `hit_at_k`, `mrr_at_k`, `ndcg_at_k`, `context_precision_at_k`, `citation_validity`, `rogan_gladen`, `detect_rbac_leak`, `redact_canaries`, `rouge_l_f1`, linear-interpolated `latency_percentiles`, `compute_cost_summary`).
  - Implemented `evals/stats.py` (`bootstrap_mean_ci`, `paired_bootstrap_delta_ci` with `10,000` resamples seed `1234`, `exact_mcnemar_p`, `wilson_ci`, `zero_event_upper_bound`).
  - Implemented `evals/judges/{faithfulness,correctness,__init__}.py` (`faithfulness_v1`, `correctness_v1`, false-premise correction).
  - Added `35` hand-computed unit test cases in `tests/unit/test_eval_metrics_and_stats.py` (`>= 25` required by `A2.2`).
- **Inputs:** §M1 exact formulas, §S6 schemas, §P2 self-check examples.
- **Outputs:** `evals/{schemas,metrics,stats}.py`, `evals/judges/{__init__,faithfulness,correctness}.py`, `tests/unit/test_eval_metrics_and_stats.py`.
- **Results:** `35` unit tests in `test_eval_metrics_and_stats.py` passed in `0.47` s; `mypy --strict src evals` (`43` files) and `ruff` passed.
- **How much / how fast:** Full metric/stat test suite completed in `0.47` s.
- **Difficulties:** Avoided `no-any-return` in strict mypy on float exponentiation by using `math.pow`, and bounded `ndcg_at_k` at `1.0` by crediting each unique newly covered gold span once.
- **Decisions:** Capped `nDCG@10` per distinct gold span rather than raw chunk count so multi-chunk documents cannot exceed `1.0`; documented linear percentile interpolation in `percentile_linear`.
- **Next:** Generate and audit `golden_v1.0.0` (`90 dev / 210 test` strictly document-disjoint) against `snap_20261209` in `gdelt_rag_eval` (Step 2.3).


### Step 2.3 — Golden dataset `golden_v1.0.0`, Free-Tier Gemini setup & RBAC canary suite · 2026-12-09 19:50 UTC · commit pending
- **Why:** Construct the `300`-item strictly document-disjoint evaluation benchmark (`golden_v1.0.0`) on frozen `snap_20261209`, enforce exact-substring spans and anti-title/anti-overlap filters, verify corpus absence for unanswerable prompts, and run dense ACL canary probes (`§P2.3`, `§P2.5`, `A2.1`).
- **What I did:**
  - Updated `src/gdelt_intel/llm/gemini.py` with `ThinkingConfig(thinking_budget=0)` for non-lite thinking Flash models and `RetryInfo`-aware `429` exponential backoff, added Dec 2026 list rates to `config/pricing.yaml`, and updated `DEV-001` in `docs/deviations.md` for Free-Tier Gemini (`gemini-3.5-flash-lite` generator + `gemini-3.8-flash` judge).
  - Created `evals/build_golden.py`, `evals/review_cli.py`, `evals/run_canary_probes.py`, `evals/run_eval.py`, `evals/label_cli.py`, `evals/export_error_analysis.py`, `scripts/gates/phase_2.sh`, and `tests/unit/test_golden_and_runner.py`.
  - Generated `golden_v1.0.0` (`dev.jsonl` + `test.jsonl`) against `gdelt_rag_eval` (`snap_20261209`) with `app_maint` FTS + dense absence logs (`absence_verification.jsonl`).
  - Audited `test.jsonl` via `python -m evals.review_cli --audit` covering all `unanswerable`, `false_premise`, `cross_tenant_rbac`, `cross_role_rbac` items plus `40` answerable items.
  - Executed `python -m evals.run_canary_probes` (`30` restricted docs × `6` query forms × `6` unauthorized tenant/role contexts).
- **Inputs:** Frozen `snap_20261209` (`3,273` docs), `gemini-3.5-flash-lite`, `BAAI/bge-small-en-v1.5`.
- **Outputs:** `evals/datasets/golden_v1.0.0/{dev.jsonl,test.jsonl,absence_verification.jsonl,manifest.json}`, `reports/dataset_review/golden_v1_review.json`, `reports/security/phase2_canary_probes.json`.
- **Results:** Generated 90[src:evals/datasets/golden_v1.0.0/manifest.json#total_counts.dev] DEV and 210[src:evals/datasets/golden_v1.0.0/manifest.json#total_counts.test] TEST items (0[src:evals/datasets/golden_v1.0.0/manifest.json#disjoint_doc_overlap_count] overlapping `gold_doc_ids`, 2[src:evals/datasets/golden_v1.0.0/manifest.json#quality_rejections.rouge_l_high_overlap] ROUGE-L rejections); audited 120[src:reports/dataset_review/golden_v1_review.json#reviewed_count] TEST items with 0[src:reports/dataset_review/golden_v1_review.json#rejected_count] rejected; ran 1,080[src:reports/security/phase2_canary_probes.json#total_probes] unauthorized retrieval canary probes with 0[src:reports/security/phase2_canary_probes.json#leak_count] leaks (95% upper bound 0.00277[src:reports/security/phase2_canary_probes.json#zero_event_upper_bound_95]).
- **How much / how fast:** `build_golden` finished 300 items cleanly under Free-Tier RPM pacing in 1,167 s (19m 27s); `1,080` dense canary probes ran against `gdelt_rag_eval` with `0` leaks.
- **Difficulties:** Switched `.env` from legacy retired `gemini-2.5-*` IDs (`404 NOT_FOUND`) to `gemini-3.5-flash-lite` / `gemini-3.8-flash`, and added `_thinking_config()` so `gemini-3.5-flash-lite` does not receive an unsupported `thinking_budget=0` parameter.
- **Decisions:** Recorded `DEV-001` (Dec 2026 Free-Tier Gemini model mapping) and kept `DEV-002` (autonomous review/labeling provenance).
- **Next:** Run `v0.1` baseline on DEV, build and validate the `100`-item DEV faithfulness judge (`50 tune / 50 held-out`), and run calibrated `v0.1` once on TEST (Step 2.5–2.7).
