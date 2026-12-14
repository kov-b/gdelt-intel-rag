# Self-Hosted Serving & Verifier Cascade (`serve/`)

OpenAI-compatible serving container, RAG throughput/cost benchmark harness, prefix-caching utilities, constrained decoding payloads, and verifier-gated cascade evaluation (`docs/PROJECT_SPEC_V2.md §D`, `ADR-016`).

## Components
- `serve/Dockerfile.vllm`: Pinned `vllm/vllm-openai:v0.11.0` container image configured for Cloud Run L4 (`PORT=8080`, `VLLM_ENABLE_PREFIX_CACHING=1`, `MAX_MODEL_LEN=8192`, `/health`).
- `serve/prompt_prefix.py`: `build_prefix_cached_messages` (invariant system prompt + `(doc_id, chunk_id)` canonical context ordering) and `measure_prefix_reuse`.
- `serve/constrained.py`: Strict `json_schema` payload builders (`build_citation_response_schema`, `build_env_answer_schema`, `build_openai_structured_payload` with vLLM `xgrammar` guided decoding).
- `serve/pareto.py`: Pure-Python SVG generator (`render_pareto_svg`) plotting `$/1k queries` vs `p95 latency (ms)` with accuracy annotations.
- `serve/bench.py`: Streaming OpenAI-compatible RAG serving sweep measuring TTFT, ITL, TPOT, throughput, constrained JSON validity, exactness, and Spot GPU cost metrics.
- `serve/eval_cascade_offline.py`: Offline `DEV` simulation comparing `always_hosted`, `always_self_hosted`, and `verifier_cascade`.
- `serve/gpu_jobs/`: Budget-guarded Spot VM launch scripts (`d1_l4_vllm_vs_sglang.sh`, `d2_h100_optimizations.sh`) with automatic `EXIT` deletion traps and `--max-run-duration` caps.

## Local Offline Simulation (`$0`)

```bash
PYTHONPATH=.:src:env:serve .venv/bin/python -m serve.eval_cascade_offline
```

Outputs `reports/serving/d4_cascade_offline_sim.json` (`offline_simulation: true`) and `reports/serving/d4_cascade_pareto.svg`.

## Live Serving Benchmark (Requires Live Endpoint / GPU Gate `D-gpu`)

```bash
PYTHONPATH=.:src:env:serve .venv/bin/python -m serve.bench \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-8B \
  --engine vllm \
  --precision bf16 \
  --gpu-type l4-spot \
  --gpu-hourly-usd 0.32 \
  --limit 200 \
  --concurrencies 1,4,8,16,32 \
  --out-json reports/serving/d1_l4_vllm_bf16.json \
  --out-svg reports/serving/d1_l4_vllm_pareto.svg
```

## Runtime Cascade Configuration (`src/gdelt_intel/config.py`)

Set `LLM_PROVIDER=cascade`, `SELF_HOSTED_BASE_URL=<vllm-or-cloud-run-url>`, `SELF_HOSTED_MODEL=Qwen/Qwen3-8B`, and `CASCADE_FALLBACK_PROVIDER=gemini` (or `vertex`). See `docs/human_gates/D-gpu.md` before enabling `-var=enable_self_hosted_gpu=true` in Terraform.
