# Technical Report — `gdelt-intel-rag` (`v2.4.0-rc1`)

**From Autonomous v1 Prototype to Audit-Hardened Multi-Track Agentic RAG, Verifiable RL Environment, Serving Cascade, and FDE Platform**

- **Date:** `2026-12-21`
- **Repository:** `kov-b/gdelt-intel-rag`
- **Release Stage:** `v2.4.0-rc1` (all `$0` core engineering complete; owner human-evidence gates and billable GPU/cloud runs explicitly pending)

---

## 1. Problem Statement & Threat Model

Enterprise risk and policy analysts need chronological, cited answers combining **live public GDELT 2.0 events** with **confidential tenant-specific policies**. Naive RAG systems fail in two dangerous ways: (1) leaking cross-tenant or higher-clearance chunks via semantic caches, vector pre-filtering, conversation history, or tool payloads; and (2) hallucinating confident answers when evidence is absent or counterfactual.

`gdelt-intel-rag` enforces **15 security invariants (`S1`–`S15`)** across PostgreSQL `18` (`pgvector`), Redis `7`, FastAPI, a stateless **MCP `2026-07-28`** server, and a bounded **LangGraph** harness: out-of-band ES256 JWT identity (`S1`), pre-`LIMIT` index ACL predicates + `FORCE ROW LEVEL SECURITY` (`S2`/`S3`), RFC 8693 token exchange & `tools.lock.json` pinning (`S4`/`S6`/`S12`), plan-before-read untrusted-data isolation (`S5`), partitioned cache re-authorization (`S7`), tamper-evident SHA-256 `audit_log` chaining (`S11`), server-issued UUIDv4 thread ownership (`S14`), and role-aware history filtering (`S15`).

---

## 2. What the Self-Audit Discovered and Changed (`Z0`–`Z5`)

After shipping `v1.1.0` (`c8ecd66`), a line-by-line audit ([docs/AUDIT_v2.md](AUDIT_v2.md)) identified critical findings (`A1`–`A9`, `N1`–`N24`):
- **Withdrawn autonomous evidence (`DEV-006`):** `v1` faithfulness judge labels (evaluated without independent human coverage/false-abstention re-validation) and the `v1.1` review were generated autonomously rather than by humans. We withdrew those claims, built `scripts/provenance_lint.py` (blocking in CI), and staged blind human-only CLIs (`Z5`, `Z6`, `C4`).
- **Benchmark-to-deployment parity (`Z2`):** The `v0.2b` benchmark used an offline reranker while the shipped API/MCP started with `reranker=None`. We moved reranking to a single canonical locus (`ADR-012`), added canonical `config_hash` exposure on `GET /version`, enforced parity checks ([parity_20261214T000132Z.json](../reports/parity/parity_20261214T000132Z.json): `PASS`), and shrank the OCI container image to 317.0[src:reports/deploy/image_z2_20261213T235700Z.json#compressed_content_mb] MB (`UID` 10001[src:reports/deploy/image_z2_20261213T235700Z.json#uid], zero PyTorch/CUDA).
- **Security hardening (`Z1`):** Added `db/migrations/0010_threads.sql` (`threads` owner RLS, artifact owner RLS, non-chained `auth_failures`), JWKS hot-reload (`N14`), error redaction (`N16`), retention (`N18`), and offboarding (`N19`). Post-fix suites passed 37[src:reports/security/mcp_suite_20261213T232236Z.json#summary.passed] / 37[src:reports/security/mcp_suite_20261213T232236Z.json#summary.total] MCP security tests, 33[src:reports/security/agent_suite_20261213T232240Z.json#summary.passed] / 33[src:reports/security/agent_suite_20261213T232240Z.json#summary.total] agent security tests, and 0[src:reports/security/z1_canary_probes.json#leak_count] / 1080[src:reports/security/z1_canary_probes.json#total_probes] canary leaks (`95%` upper bound 0.00277[src:reports/security/z1_canary_probes.json#zero_event_upper_bound_95]). Counterweight: automated suites test modeled attack vectors rather than live production WAF exposure.
- **Corpus v2 & `halfvec(384)` (`Z5`):** Replaced templated `v1` tenant docs with 415[src:reports/ingest/z5_corpus_diversity_d1.json#tenants.acme_corp.total_docs] docs per demo tenant (260[src:reports/ingest/z5_corpus_diversity_d1.json#tenants.acme_corp.public_source_original_docs] real public-domain/`CC-BY-4.0` docs + 150[src:reports/ingest/z5_corpus_diversity_d1.json#tenants.acme_corp.eval_only_memo_docs] eval-only memos + 5[src:reports/ingest/z5_corpus_diversity_d1.json#tenants.acme_corp.adversarial_docs] adversarial docs, max family share 0.012048[src:reports/ingest/z5_corpus_diversity_d1.json#tenants.acme_corp.max_family_share]). `halfvec(384)` across 56825[src:reports/ingest/z5_halfvec_storage.json#chunks_measured] chunks cut vector column storage by 0.4976[src:reports/ingest/z5_halfvec_storage.json#column_storage_reduction_ratio] and HNSW index bytes by 0.4285[src:reports/ingest/z5_halfvec_storage.json#hnsw_index_reduction_ratio] (total DB 610.01[src:reports/ingest/z5_halfvec_storage.json#database_size_mb] MB, fitting Neon's `1 GB` free tier).

---

## 3. Verifiable RL Environment & Hardened Sandbox (`Phase B`)

`env/gdelt_env/` packages the evaluation system into a `verifiers`-compatible environment (`load_environment`):
- **Disjoint Temporal Splits (`B1`):** 5000[src:reports/env_v2/b1_taskset_manifest.json#counts.train] `train` tasks from `snap_train_v2` (`train_gemini_docs =` 0[src:reports/env_v2/b1_taskset_manifest.json#l1_guard.train_gemini_docs]), 500[src:reports/env_v2/b1_taskset_manifest.json#counts.dev] `dev` tasks, and 1000[src:reports/env_v2/b1_taskset_manifest.json#counts.test] `test` tasks with zero gold document overlap across splits.
- **Deterministic Verifiers & Reward Pre-Audit (`B2`–`B3`):** Answer rewards are strictly gated behind citation validity and span support. Against `7` degenerate policies on `500` `dev` tasks, `honest_reference` scored 0.9635[src:reports/rl/reward_pre_audit.json#rows[0].mean_reward], beating `cite_all` by +0.727[src:reports/rl/reward_pre_audit.json#honest_margin_over_degenerate.cite_all] and `wrong_format` by +1.7635[src:reports/rl/reward_pre_audit.json#honest_margin_over_degenerate.wrong_format].
- **Hardened Public Sandbox (`B5`) & Live Split (`B6`):** Exports only 50997[src:reports/security/sandbox_escape_suite.json#parquet.rows] public `events` rows (0[src:reports/security/sandbox_escape_suite.json#parquet.canary_hits] canaries) into `gdelt-intel-sandbox:v2.1` (`--network none --read-only --pids-limit 64 --memory 256m --cap-drop ALL`); `6/6` escape probes contained (infinite loop killed in 1566[src:reports/security/sandbox_escape_suite.json#probes[3].duration_ms] ms). Weekly post-cutoff split `live-202651` ingested 6322[src:reports/env_v2/live_split_latest.json#post_cutoff_events] rows into 60[src:reports/env_v2/live_split_latest.json#task_count] tasks.

---

## 4. Single-GPU LoRA GRPO Training Stack (`Phase C`)

`train/` prepares `Qwen/Qwen3-8B` (`Apache-2.0`, cutoff `2026-03`) for post-cutoff grounded RAG RL (`ADR-015`, [model_card.md](model_card.md)):
- **`L1` Hygiene Guard:** Verified all 5000[src:reports/rl/c_l1_train_audit.json#train_tasks_checked] `train` tasks contain 0[src:reports/rl/c_l1_train_audit.json#gemini_hits] Gemini references and 0[src:reports/rl/c_l1_train_audit.json#canary_context_hits] canary markers.
- **4-Mode Reward Ablation Precheck (offline simulation, not live RL rollouts):** On 500[src:reports/rl/c_ablation_precheck_offline.json#dev_tasks] `dev` tasks ([c_ablation_precheck_offline.json](../reports/rl/c_ablation_precheck_offline.json)), `full` reward kept `min_honest_margin =` 0.727[src:reports/rl/c_ablation_precheck_offline.json#modes[0].min_honest_margin], while `correctness_only` collapsed to 0.0[src:reports/rl/c_ablation_precheck_offline.json#modes[1].min_honest_margin] (ungrounded `citation_free` and `invent_ids` tied `honest_reference` at 0.68[src:reports/rl/c_ablation_precheck_offline.json#modes[1].degenerate_means.invent_ids]) and `no_citation_gating` allowed `invent_ids` to score +0.52[src:reports/rl/c_ablation_precheck_offline.json#modes[3].degenerate_means.invent_ids].
- **Pending Execution:** `run_trl_grpo` lazy-imports `torch`/`transformers`/`peft`/`trl` and has not run on CUDA yet; Spot A100 scripts (`<= $230` hard cap), `C4-hacking` (`50 + 20` human rollout audit), and `C5` paired evaluation await [C-gpu.md](human_gates/C-gpu.md).

---

## 5. Self-Hosted Serving & Verifier-Gated Cascade (`Phase D`)

`serve/` and `src/gdelt_intel/llm/{openai_compat,cascade}.py` (`ADR-016`) implement OpenAI-compatible serving with strict `json_schema` decoding (`xgrammar`), KV prefix-ordered prompting (`build_prefix_cached_messages`), streaming TTFT/ITL/TPOT benchmarking, and deterministic verifier-gated fallback from `self_hosted` -> hosted (`gemini`/`vertex`) using `CASCADE_ALLOWED_SOURCE_IDS`.
- **Offline `DEV` Cascade Simulation (not live GPU throughput):** Across 500[src:reports/serving/d4_cascade_offline_sim.json#dev_tasks] tasks, `verifier_cascade` scored `answerable_exact.mean =` 0.9853[src:reports/serving/d4_cascade_offline_sim.json#configurations.verifier_cascade.answerable_exact.mean] (`always_self_hosted` = 0.8735[src:reports/serving/d4_cascade_offline_sim.json#configurations.always_self_hosted.answerable_exact.mean]) with `fallback_rate =` 0.086[src:reports/serving/d4_cascade_offline_sim.json#cascade_stats.fallback_rate] at simulated `cost_usd_per_1k_queries =` 0.153[src:reports/serving/d4_cascade_offline_sim.json#configurations.verifier_cascade.cost_usd_per_1k_queries] vs 0.5[src:reports/serving/d4_cascade_offline_sim.json#configurations.always_hosted.cost_usd_per_1k_queries] hosted.
- **Scale-to-Zero L4 Terraform (`D3`):** [gpu_serving.tf](../infra/terraform/gpu_serving.tf) defaults `enable_self_hosted_gpu = false`, `min_instance_count =` 0[src:reports/deploy/d3_terraform_validation.json#invariants_verified.min_instance_count], `INGRESS_TRAFFIC_INTERNAL_ONLY`, 0[src:reports/deploy/d3_terraform_validation.json#invariants_verified.unauthenticated_allUsers_bindings] `allUsers` bindings, and 0[src:reports/deploy/d3_terraform_validation.json#checks.terraform_validate_json.error_count] validation errors. Live Spot L4/H100 sweeps await [D-gpu.md](human_gates/D-gpu.md).

---

## 6. Applied AI / Forward-Deployed Product Track (`Phase E`)

`onboarding/` and `src/gdelt_intel/api/{rate_limit,feedback}.py` (`ADR-017`) harden the API for demos and customer onboarding:
- **Demo Hardening (`E1`):** Per-IP and per-identity Redis token buckets (`ScopedTokenBucket`), UTC-day spend kill switch (`DailySpendKillSwitch`, HTTP `503`), `GET /status`, escaped HTML `GET /status/page`, and Privacy/AI notices.
- **Onboarding Kit (`E2`–`E3`):** Multi-format parsers (`md`, `txt`, `html`, `docx`, `pdf`), SSRF-checked `robots.txt` URL connector, PII screening, and `eval_report.py`. Synthetic `demo_fintech` run ingested 30[src:reports/onboarding/e2_demo_onboarding_report.json#ingested_docs] docs (2[src:reports/onboarding/e2_demo_onboarding_report.json#redacted_pii_docs] redacted, 4[src:reports/onboarding/e2_demo_onboarding_report.json#pii_findings_total] PII findings) in 114.57[src:reports/onboarding/e2_demo_onboarding_report.json#time_to_first_answer_ms] ms TTFA. Counterweight: E3 report figures (0.95[src:reports/onboarding/e3_demo_tenant_report.json#configurations.verifier_cascade.exact_accuracy] exact, 8.0[src:reports/onboarding/e3_demo_tenant_report.json#configurations.verifier_cascade.monthly_cost_usd] vs 25.0[src:reports/onboarding/e3_demo_tenant_report.json#configurations.always_hosted.monthly_cost_usd] USD/month) are offline placeholder simulations pending owner review (`E-review`).
- **RLS Feedback Loop (`E4`):** Migration `0012_feedback_and_tenants.sql` enforces `FORCE ROW LEVEL SECURITY` on `feedback`: `demo_fintech` sees 3[src:reports/onboarding/e4_feedback_loop_demo.json#rls_isolation_verified.demo_fintech_visible_rows] rows while cross-tenant `acme_corp` sees 0[src:reports/onboarding/e4_feedback_loop_demo.json#rls_isolation_verified.cross_tenant_acme_visible_rows]; 2[src:reports/onboarding/e4_feedback_loop_demo.json#exported_regression_cases_count] synthetic regressions exported to `evals/datasets/feedback_regressions.jsonl`.

---

## 7. Honest Evidence Matrix, Remaining Gates & Reproduction

| Gate | Type | Status | Action Needed |
| --- | --- | --- | --- |
| `Z5-review` | Human (`$0`) | `waiting` | Blindly review `>= 80` items in `evals/_agent_drafts/golden_v2_candidates.jsonl` |
| `Z6-eval` | Human (`$0`) | `waiting` | Label `150` judge items + `50` second-annotator kappa subset + `100` DEV traces |
| `B-review` | Human (`$0`) | `waiting` | Spot-check `450`-task RL sample before `B7`/`B8` |
| `E-review` | Human (`$0`) | `waiting` | Time `~100`-doc onboarding walkthrough, review `30` E3 items, record 2-min video |
| `Z0-cloud` / `Z4-deploy` | Cloud | `deferred` | Paid GCP billing, budgets, GPU quotas, free-tier deploy |
| `C-gpu` / `D-gpu` | Spot GPU | `waiting` | `C0` pilot (`<= $5`), `C2`/`C3` (`<= $230`), `D1`/`D2`/`D3` serving benchmarks |

Reproduce every local check with `make up`, `.venv/bin/python scripts/privacy_check.py`, `.venv/bin/ruff check .`, `.venv/bin/mypy --strict src evals env serve onboarding train`, `.venv/bin/python scripts/date_literal_lint.py`, `.venv/bin/python scripts/provenance_lint.py`, and `.venv/bin/pytest --cov=gdelt_intel --cov-fail-under=85 -q`.
