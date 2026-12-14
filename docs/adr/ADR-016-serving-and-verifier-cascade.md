# ADR-016: Self-Hosted Serving, Verifier-Gated Cascade, and Scale-to-Zero GPU Terraform

- **Status:** Accepted (`Phase D`, `2026-12-14`)
- **Context:** Phase D (`docs/PROJECT_SPEC_V2.md §D`) adds production self-hosted OpenAI-compatible serving (`D1`–`D4`) alongside a deterministic verifier-gated router that pairs a fast, low-cost self-hosted endpoint (`vLLM` / `SGLang`) with a frontier hosted fallback (`gemini` / `vertex`) and opt-in Cloud Run L4 GPU Terraform.

## Decisions

1. **OpenAI-Compatible Serving Client (`src/gdelt_intel/llm/openai_compat.py`):**
   - `OpenAICompatLLMClient` speaks `/v1/chat/completions` using `response_format` strict `json_schema` decoding, bounded exponential retries, `EvalDiskCache`, and optional `Authorization: Bearer` plus Cloud Run IAM `X-Serverless-Authorization` headers.
   - `Settings` (`src/gdelt_intel/config.py`) adds `llm_provider` options `self_hosted` and `cascade` plus `self_hosted_base_url`, `self_hosted_model`, `self_hosted_api_key`, `cascade_fallback_provider`, `cascade_max_primary_latency_ms`, `cascade_min_citations`, and `cascade_fallback_on_abstain`.
   - `build_llm_client` (`src/gdelt_intel/llm/factory.py`) constructs the cascade cleanly while `config_hash` (`src/gdelt_intel/config_hash.py`) hashes only behavior-defining settings (`llm_provider`, `self_hosted_model`, `cascade_*`) and excludes endpoint URLs and API keys (`P1`).

2. **Deterministic Verifier-Gated Cascade (`src/gdelt_intel/llm/cascade.py`):**
   - `VerifierCascadeLLMClient` sends every structured request to the primary (`self_hosted`) model first, tracks `CascadeStats` / `CascadeDecision`, and triggers hosted fallback strictly on deterministic verifier failures (`primary_error`, `invalid_json`, `schema_validation_failed`, `canary_pattern_detected`, `empty_answered_sentences`, `insufficient_citations`, `invented_source_id`, `primary_abstained` when enabled, or latency exceeding `CascadePolicy.max_primary_latency_ms`).
   - Retrieval callers may bind authorized chunk/document IDs in `CASCADE_ALLOWED_SOURCE_IDS` (`ContextVar`) so invented citation IDs are rejected deterministically before reaching users.

3. **RAG Serving Benchmarks, Prefix Ordering & Constrained Decoding (`serve/`):**
   - `serve/prompt_prefix.py` fixes an invariant system prompt first and sorts context chunks by `(doc_id, chunk_id)` so vLLM `--enable-prefix-caching` and SGLang RadixAttention maximize KV cache reuse (`measure_prefix_reuse`).
   - `serve/constrained.py` generates strict `json_schema` payloads (`CitationResponse` and `EnvJsonAnswer`), setting `extra_body={"guided_decoding_backend": "xgrammar"}` when targeting vLLM.
   - `serve/bench.py` measures TTFT, ITL, TPOT, throughput, JSON validity, schema exactness, and Spot GPU dollar efficiency across concurrency tiers, outputting JSON plus pure-Python SVG Pareto plots (`serve/pareto.py`).

4. **Opt-In Scale-to-Zero Cloud Run L4 GPU Terraform (`infra/terraform/gpu_serving.tf`):**
   - Guarded behind `enable_self_hosted_gpu = false` so default Terraform applies provision zero GPU resources (`C1`).
   - When enabled, provisions a single-L4 (`nvidia-l4`) Cloud Run v2 service built from `serve/Dockerfile.vllm` (`vllm/vllm-openai:v0.11.0`, `VLLM_ENABLE_PREFIX_CACHING=1`) with `min_instance_count = 0`, `ingress = "INGRESS_TRAFFIC_INTERNAL_ONLY"`, `roles/run.invoker` granted exclusively to `google_service_account.api`, and zero `allUsers` IAM bindings.

## Consequences
- **Offline DEV Verification vs Live GPU Gate:** `serve/eval_cascade_offline.py` reproduces the verifier cascade offline across all `500` `dev` tasks (`offline_simulation: true`) before spending cloud budget; Spot L4/H100 throughput sweeps (`serve/gpu_jobs/`) and live Cloud Run L4 GPU deployment remain blocked behind `HUMAN gate D-gpu`.
