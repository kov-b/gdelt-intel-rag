# HUMAN gate D-gpu — Spot L4/H100 Serving Benchmarks & Cloud Run GPU Sign-Off

- **Phase / step:** `D1`–`D3` / `D-gpu` (`docs/PROJECT_SPEC_V2.md §D`, `AGENTS.md §8 C1`, `H1`)
- **Why a human must do this:** Under `AGENTS.md §8 C1` and `H1`, only the repository owner may authorize billable Spot GPU VMs (`D1-l4`, `D2-h100`) or apply `enable_self_hosted_gpu = true` on GCP Cloud Run L4 (`D3`).
- **Staged `$0` Deliverables Ready:**
  - OpenAI-compatible client & verifier cascade router: [`src/gdelt_intel/llm/openai_compat.py`](../../src/gdelt_intel/llm/openai_compat.py), [`src/gdelt_intel/llm/cascade.py`](../../src/gdelt_intel/llm/cascade.py), [`src/gdelt_intel/llm/factory.py`](../../src/gdelt_intel/llm/factory.py)
  - RAG serving harness, prefix ordering, constrained schemas, SVG Pareto & GPU job scripts: [`serve/`](../../serve/README.md), [`serve/gpu_jobs/d1_l4_vllm_vs_sglang.sh`](../../serve/gpu_jobs/d1_l4_vllm_vs_sglang.sh), [`serve/gpu_jobs/d2_h100_optimizations.sh`](../../serve/gpu_jobs/d2_h100_optimizations.sh)
  - Paired offline `DEV` simulation & chart (`offline_simulation: true`, not live GPU throughput): [`reports/serving/d4_cascade_offline_sim.json`](../../reports/serving/d4_cascade_offline_sim.json), [`reports/serving/d4_cascade_pareto.svg`](../../reports/serving/d4_cascade_pareto.svg)
  - Scale-to-zero Cloud Run L4 GPU Terraform (`enable_self_hosted_gpu = false` default, `min_instance_count = 0`, `INGRESS_TRAFFIC_INTERNAL_ONLY`, validated clean): [`infra/terraform/gpu_serving.tf`](../../infra/terraform/gpu_serving.tf), [`reports/deploy/d3_terraform_validation.json`](../../reports/deploy/d3_terraform_validation.json)
- **Deferred Workloads & Cost Guardrails (Requires `Z0-cloud` Prerequisite):**
  1. Complete [`docs/human_gates/Z0-cloud.md`](Z0-cloud.md) (paid GCP billing + budgets + GPU quotas `GPUS_ALL_REGIONS=1`, L4, H100).
  2. **`D1-l4` Spot L4 vLLM vs SGLang (`~$0.32/hr`, hard `7200s` cap + `EXIT` delete trap):**
     ```bash
     export GCP_PROJECT_ID=<your-project>
     bash serve/gpu_jobs/d1_l4_vllm_vs_sglang.sh
     ```
  3. **`D2-h100` Spot H100 Prefix Cache + `xgrammar` + FP8 Parity (`~$2.40/hr`, hard `14400s` cap + `EXIT` delete trap):**
     ```bash
     export GCP_PROJECT_ID=<your-project>
     bash serve/gpu_jobs/d2_h100_optimizations.sh
     ```
  4. **`D3` Scale-to-Zero Cloud Run L4 GPU Deploy & Teardown Verification:**
     Build and push `serve/Dockerfile.vllm`, apply Terraform with `-var=enable_self_hosted_gpu=true -var=gpu_image_uri=<artifact-registry-uri>`, confirm `min_instance_count = 0` after idle timeout, test API -> internal Cloud Run GPU invocation via `X-Serverless-Authorization`, and disable or destroy when finished.
  5. Update `Status:` below to `done (<YYYY-MM-DD>, <your-id>)` once approved/executed.
- **Status:** partial (2026-12-24, kov — `D1-l4` live On-Demand L4 `2×2` benchmark completed in `asia-southeast1-b` and VM deleted (`0` VMs / `0` disks); `D2-h100` quota-gated, `D3` pending)
- **`D1-l4` Verified Artifacts (`Qwen/Qwen3-8B`, `g2-standard-8`, `1× NVIDIA L4`, `200 GB pd-ssd`, On-Demand `\$0.80/hr`, `41` DEV RAG tasks × `c=1,4,8,16`):**
  - [`reports/serving/d1_l4_vllm_bf16.json`](../../reports/serving/d1_l4_vllm_bf16.json) / [`.svg`](../../reports/serving/d1_l4_vllm_bf16_pareto.svg)
  - [`reports/serving/d1_l4_vllm_fp8.json`](../../reports/serving/d1_l4_vllm_fp8.json) / [`.svg`](../../reports/serving/d1_l4_vllm_fp8_pareto.svg)
  - [`reports/serving/d1_l4_sglang_bf16.json`](../../reports/serving/d1_l4_sglang_bf16.json) / [`.svg`](../../reports/serving/d1_l4_sglang_bf16_pareto.svg)
  - [`reports/serving/d1_l4_sglang_fp8.json`](../../reports/serving/d1_l4_sglang_fp8.json) / [`.svg`](../../reports/serving/d1_l4_sglang_fp8_pareto.svg)
  - Note: US Spot/On-Demand L4 zones had `ZONE_RESOURCE_POOL_EXHAUSTED`; `asia-southeast1-b` ran cleanly (`~48 min` VM runtime ≈ `~\$0.64` credit, `$0` cash).
