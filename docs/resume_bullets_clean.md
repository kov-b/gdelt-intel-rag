# Resume Bullets — `gdelt-intel-rag`

> **Under revision for `v2.0-base`:** All pre-audit `v1.x` claims withdrawn in [docs/AUDIT_v2.md](docs/AUDIT_v2.md) `§6` (`DEV-006`) have been removed below. Only pre-audit engineering/systems findings that survive `§6` are retained here until `v2.0-base` human-validated benchmarks complete (`scripts/claims.py strip docs/resume_bullets.md > docs/resume_bullets_clean.md`).

**Governed Agentic RAG Platform for Real-Time Event Intelligence** — Python `3.12`, FastAPI, PostgreSQL `18` + `pgvector`, LangGraph, MCP (`2026-07-28`), AG-UI, OpenTelemetry, Redis, Cloud Run-ready Terraform IaC · `github.com/kov-b/gdelt-intel-rag`

---

## Surviving Pre-Audit Bullets (`AUDIT_v2.md §6`)

### Isolation, Retrieval Storage & Governance

- Enforced multi-tenant database isolation (`pre-LIMIT` SQL ACL predicates + PostgreSQL `FORCE ROW LEVEL SECURITY` with transaction-local `set_config(..., true)` on least-privilege `app_reader`), measuring 0 leaks across 1,080 canary probes (95% upper bound 0.00277) and 30 TEST RBAC attack queries.
- Tuned PostgreSQL `18` + `pgvector` `0.8` HNSW (`hnsw.iterative_scan = relaxed_order`, `ef_search = 160`) under `FORCE ROW LEVEL SECURITY`, recovering selective `0.98%` filter `ANN Recall@20` from 0.5054 to 1.0000 at 2.69 ms `p50`.
- Built tamper-evident SHA-256 `audit_log` chaining (`SECURITY DEFINER` Postgres trigger + `0009` advisory lock ordering verified across 3,634 audit rows), GDPR soft-delete invisibility in 8.77 ms, full purge in 54.03 ms, and cold `pg_dump` restore **RTO** of 3.472 s.

### Ingestion, Security Suites & CI Gates

- Engineered an async GDELT `2.0` ingestion pipeline (MD5-verified `15`-min slot ledger, idempotent upserts, CPU ONNX embeddings at 46.75 docs/s) distilling 291,812 raw rows into 2,958 Event Cards with 0.0 missing slots over 72.0 hours.
- Mapped OWASP LLM Top 10 (`2026`) and Agentic Top 10 (`ASI01–ASI10`) controls across stateless MCP `2026-07-28` and LangGraph safety tests (pre-audit `v1` baseline: 32 / 32 MCP and 28 / 28 agent tests; superseded by `v2.x` `37/37` and `33/33` suites below).
- Engineered Cloud Run-ready Terraform IaC passing `fmt`/`validate`/`tflint`/`trivy` and automated CI regression gates (`gitleaks`, `trivy`, SBOM, [regression_gate_demo.json](reports/deploy/regression_gate_demo.json)).


---

## Verified `v2.x` Engineering Bullets (`v2.5.0`, Real Local & Cloud/GPU Measurements Only)

### Retrieval, Agentic Harness & Multi-Provider Engineering (`v2.5` Sealed `TEST` + `v2.6` DEV Ablations)
- Engineered ACL-predicated exact-ID hybrid retrieval, `1600`-char reranker doc truncation, raw-question filter parsing, modularized `agent/nodes/`, CAMEO `root_code`/multi-hop planning, and first-class `openai`+`anthropic` LLM clients with `cached_input_tokens` telemetry. On `golden_v2.0.0` **DEV (`n = 150`)** paired vs `v0.2c`, raised `recall_at_5` *(old retrieval scoring, incl. `metrics` — `DEV-011`; do not compare against post-PR-#15 retrieval scores)* from 0.344881 to 0.627232 (+0.282351, `McNemar p =` 0.00000001) and `answer_correctness` from 0.243243 to 0.567568; on **sealed `TEST` (`n = 292`, Vertex AI `global`)**, achieved `recall_at_5` *(old scoring, incl. `metrics`)* 0.626803, `answer_correctness` 0.636792 (`coverage` 0.806604, `false_abstention_rate` 0.193396, `abstention_accuracy` 1.0), and 0 / 30 RBAC leaks (`95%` upper 0.095034); note `faithfulness_observed` 0.795322 is unadjusted pending human `Z6-eval` labels.
- In `v2.6` (frozen commit `9a5f965`, `golden_v2.0.0` **DEV only**, sealed `golden_v2.1.0` and `TEST` untouched), added GIN-accelerated exact-ID pinning, `query_event_metrics` `total_mentions`, structured chronological `root_code` timelines (capped at `15` events with explicit truncation notice), and deterministic timeline code scoring, lifting DEV `recall_at_5` (new scoring excl. `metrics`, `n = 101`) from 0.689334 to 0.944569 (+0.255236, `hit_at_5` 1.0) and `answer_correctness` (`n = 111`) from 0.567568 to 1.0 (+0.432432, 0 RBAC leaks); caveat: DEV-only gains on templated questions (exact-ID lookup plus structured country / CAMEO root code / date timeline queries).

### Self-Audit, Parity, Cloud Deploy & Storage (`Z0`–`Z5`)
- Audited my own `v1.1.0` agentic RAG platform (`docs/AUDIT_v2.md`: `A1`–`A9`, `N1`–`N24`), withdrew autonomous `v1` judge labels (`DEV-006`), locked `22` permanent audit regression tests (all strict-`xfail` markers removed), shrank the hardened OCI container to 317.0 MB (`UID` 10001, zero PyTorch/CUDA), and enabled blocking `date_literal_lint.py`, `provenance_lint.py`, and counterweight CI gates.
- Deployed the full GCP Terraform stack (`Cloud SQL PG16 + Memorystore Redis + Cloud Run api/mcp/migrate/seed`, `min_instance_count = 0`) live in `us-central1`, passing `/parity-check` against Cloud Run `/version` ([parity_20261225T024232Z.json](reports/parity/parity_20261225T024232Z.json): `PASS`), end-to-end `cloud_smoke.py` (0 canary leaks, public MCP HTTP 403, AG-UI SSE 36 events, 5/5 warm queries `p50` 3436.88 ms), and 10× genuine `0→1` Cloud Run cold starts (`p50` 21099.1 ms / `p95` 21784.76 ms), before tearing down cleanly (`$0.00/mo` recurring; ephemeral smoke teardown, not sustained load).
- Passed post-fix adversarial suites (`Z1`): 37 / 37 MCP security tests, 33 / 33 agent security tests, and 0 / 1080 hybrid canary leaks (`95%` upper bound 0.00277); note automated probes do not cover live internet WAF traffic.
- Replaced templated `v1` documents with 415 docs per demo tenant (260 public-domain/`CC-BY-4.0` + eval-only memos; max family share 0.012048) and migrated embeddings to `halfvec(384)`, cutting vector column bytes by 0.4976 and HNSW index bytes by 0.4285 across 56825 chunks (610.01 MB total DB).

### Research Engineer (`B` + `C` — Pre-GPU Verified)
- Built a `verifiers`-compatible RL environment over live GDELT (5000 `train` / 500 `dev` / 1000 `test` disjoint tasks, 0 Gemini hits across 5000 `train` tasks, live weekly split `live-202651` with 6322 post-cutoff events), plus a network-isolated Docker/DuckDB sandbox (50997 public rows, 0 canaries, `6/6` escape probes contained).
- Engineered a LoRA GRPO training & reward-ablation suite (`Qwen/Qwen3-8B`, `L1` guard, `50 + 20` `human:<id>` hacking-audit CLI, paired `TEST` comparator); offline verifier precheck across `n =` 500 `dev` tasks confirmed `full` reward scores strictly above all `7` degenerate policies (`min_honest_margin =` 0.727) while `correctness_only` collapses to 0.0 (GPU training pending `HUMAN gate C-gpu`).

### Inference / Systems (`D`) & Applied AI / FDE (`E`)
- Implemented an OpenAI-compatible client (`X-Serverless-Authorization`), deterministic verifier-gated `self_hosted -> hosted` cascade router, streaming TTFT/TPOT benchmark harness with KV prefix ordering & `xgrammar` schemas, and scale-to-zero Cloud Run L4 Terraform (`min_instance_count =` 0, unauth HTTP 403). Benchmarked `Qwen/Qwen3-8B` live on `1× NVIDIA L4` (`656` requests, `0` errors, `1.0` schema validity & `1.0` `c=1` exactness across all `4` configs): `SGLang FP8` hit 80.04 `tok/s` ($2.7764/1M out, TPOT 36.659 ms) and `vLLM FP8` hit 77.74 `tok/s` ($2.8585/1M out), a `+52%–60%` throughput jump over `BF16` (51.12 / 49.94 `tok/s`). Deployed live scale-to-zero Cloud Run L4 (`Qwen/Qwen3-8B-FP8`, `32Gi` RAM, `xgrammar` valid; `vLLM v0.11.0` reported `0` cached prefix tokens) and verified live `VerifierCascadeLLMClient` end-to-end (10 / 10 exact, 0 leaks, plus live Vertex AI fallback probe; `n = 10` smoke sample, `D2-h100` quota-gated).
- Hardened multi-tenant demos with per-IP/identity rate limits, UTC-day spend kill switch (`HTTP 503`), `/status` & `/status/page`, pure-Python MD/TXT/HTML/DOCX/PDF onboarding kit (synthetic `demo_fintech`: 30 docs ingested, 2 PII docs redacted; ingest+retrieval smoke without an LLM call), and `FORCE RLS` feedback loop (3 own rows vs 0 cross-tenant rows, 2 regressions exported).
