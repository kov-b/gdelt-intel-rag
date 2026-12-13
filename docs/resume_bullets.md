# Resume Bullets — `gdelt-intel-rag`

> **Strict Honesty Note (`§R3`):** All metrics below carry verified `[src:...]` tags referencing immutable JSON artifacts in this repository (`scripts/claims.py strip docs/resume_bullets.md > docs/resume_bullets_clean.md`). Tenant data is synthetic (`demo tenants`); `L1`–`L3` evaluations and `DEV-004` pre-apply cloud validations are labeled honestly.

**Governed Agentic RAG Platform for Real-Time Event Intelligence** — Python `3.12`, FastAPI, PostgreSQL `18` + `pgvector`, LangGraph, MCP (`2026-07-28`), AG-UI, OpenTelemetry, Redis, Terraform, Google Cloud Run · `github.com/kov-b/gdelt-intel-rag`

---

## Version A — Applied AI / GenAI Engineer

- Raised retrieval `Recall@5` from 0.408[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.recall_at_5] (`v0.1`) to 0.504[src:evals/results/v0.2b_hybrid_rerank__2026-12-09T22-18-02Z.json#metrics.recall_at_5] (`v0.2b`, paired `Hit@5` McNemar `p =` 0.002102[src:evals/results/v0.2b_hybrid_rerank__2026-12-09T22-18-02Z.json#paired_vs.hit_at_5_mcnemar_p]) and `MRR@10` from 0.312[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.mrr_at_10] to 0.383[src:evals/results/v0.2b_hybrid_rerank__2026-12-09T22-18-02Z.json#metrics.mrr_at_10] on a document-disjoint `210`-query benchmark by replacing dense search with permission-pre-filtered hybrid RRF (`k = 60`) and an ONNX cross-encoder reranker.
- Built a bounded LangGraph agent (`plan-before-read`, deterministic ID citation verifier, abstention gate) that lifted Rogan-Gladen faithfulness from 94.2%[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.faithfulness_corrected] to 96.2%[src:evals/results/v0.3_harness_mcp__2026-12-10T05-48-55Z.json#metrics.faithfulness_corrected] (`v0.3`) and abstention accuracy to 100.0%[src:evals/results/v0.3_harness_mcp__2026-12-10T05-48-55Z.json#metrics.abstention_accuracy] across `50` unanswerable/false-premise TEST probes while cutting cost to $0.50[src:evals/results/v0.3_harness_mcp__2026-12-10T05-48-55Z.json#metrics.cost_usd_per_1k_queries] / `1K` queries.
- Engineered an SQL-derived chronological timeline workflow with `±1` UTC day lag verification and progressive post-verification AG-UI streaming, reaching 1.0[src:evals/results/v1.1_timeline_test__20261213T085157Z.json#metrics.kendall_tau] chronological Kendall tau and 1.0[src:evals/results/v1.1_timeline_test__20261213T085157Z.json#metrics.date_accuracy] date accuracy across `30` TEST timelines.
- Validated a separate binary NLI faithfulness judge across `100` DEV labels (held-out `TPR` 1.000[src:reports/judge_validation/faithfulness_v1.json#held_out.tpr] / `TNR` 1.000[src:reports/judge_validation/faithfulness_v1.json#held_out.tnr]) and integrated a `1,080`-probe CI regression gate blocking merges on RBAC leaks (`5` injected failures caught cleanly, [regression_gate_demo.json](reports/deploy/regression_gate_demo.json)).

---

## Version B — AI Platform / Backend / Cloud Engineer

- Engineered an async GDELT `2.0` ingestion pipeline (MD5-verified `15`-min slot ledger, idempotent upserts, CPU ONNX embeddings at 46.75[src:reports/ingest/phase1_backfill_72h.json#embed_throughput_docs_per_sec] docs/s) distilling 291,812[src:reports/ingest/phase1_backfill_72h.json#funnel.rows_parsed] raw rows into 2,958[src:reports/ingest/phase1_backfill_72h.json#funnel.selected] Event Cards with 0.0[src:reports/freshness/freshness_slo_20261213T083734Z.json#contiguous_slot_window.missing_slot_rate] missing slots over 72.0[src:reports/freshness/freshness_slo_20261213T083734Z.json#window_hours] hours.
- Tuned PostgreSQL `18` + `pgvector` `0.8` HNSW (`hnsw.iterative_scan = relaxed_order`, `ef_search = 160`) with `FORCE ROW LEVEL SECURITY`, recovering selective `0.98%` filter `ANN Recall@20` from 0.5054[src:reports/retrieval/phase3_ann_sweep.json#points[8].ann_recall_at_20] to 1.0000[src:reports/retrieval/phase3_ann_sweep.json#points[12].ann_recall_at_20] at 2.69 ms[src:reports/retrieval/phase3_ann_sweep.json#points[12].p50_ms] `p50`.
- Implemented a partition-isolated Redis semantic cache (`float16` cosine `>=` 0.98[src:reports/cache/threshold_sweep_20261213T024508Z.json#chosen_threshold], `0` near-miss false positives across 240[src:reports/cache/threshold_sweep_20261213T024508Z.json#total_pairs] pairs) cutting `30%`-repeat query cost by 25.51%[src:reports/evals/phase6_cache_quality.json#cost_reduction_30pct_repeat_pct] and load-tested to 50[src:evals/results/v0.4_load_fake_llm__2026-12-13T03-16-07Z.json#capacity_max_users] concurrent simulated users (`4,800.0 ms` `p95`, 0.0[src:evals/results/v0.4_load_fake_llm__2026-12-13T03-16-07Z.json#steps[3].error_rate] error rate).
- Packaged a hardened non-root multi-stage container (`UID 10001`, 1,228.8[src:reports/deploy/image_20261213T074352Z.json#compressed_content_mb] MB OCI transfer, baked offline ONNX models, 3,151.11 ms[src:reports/deploy/container_smoke_20261213T074805Z.json#cold_start.latency_ms.p50] `p50` container cold start) plus GCP Cloud Run/SQL Terraform IaC passing `fmt`, `validate`, `tflint`, and `trivy` (`0` HIGH/CRITICAL misconfigurations).
- Instrumented end-to-end OpenTelemetry spans (`W3C traceparent` over MCP `_meta`, prompt capture disabled) and verified `6` fault scenarios cleanly alongside cold `pg_dump` restore **RTO** of 3.472 s[src:reports/governance/restore_drill_20261213T043809Z.json#rto_sec].

---

## Version C — Forward-Deployed / Solutions AI Engineer

- Delivered a governed event-intelligence copilot for risk analysts across synthetic demo tenants (`acme_corp`, `beta_bank`, `global_public`) with verified citations, chronological timelines (`date_accuracy =` 1.0[src:evals/results/v1.1_timeline_test__20261213T085157Z.json#metrics.date_accuracy]), abstention accuracy of 100.0%[src:evals/results/v0.4_nocache__2026-12-13T03-39-30Z.json#metrics.abstention_accuracy], and an AG-UI streaming console.
- Built operational governance controls: GDPR document soft-delete invisibility in 8.77 ms[src:reports/governance/v0.5_governance_summary.json#deletion_sla.delete_to_invisible_ms], full Postgres + checkpoint purge in 54.03 ms[src:reports/governance/v0.5_governance_summary.json#deletion_sla.hard_delete_ms], zero-downtime `kid` rotation, and dual-column embedding rollback (`Recall@5` delta +0.026923[src:reports/governance/embedding_migration_20261213T045803Z.json#paired_delta_v2_vs_v1.recall_at_5_delta] rejected vs +20.537[src:reports/governance/embedding_migration_20261213T045803Z.json#storage_delta_mb] MB overhead).
- Executed two rounds of structured error coding (`100` DEV L1/L2 traces + `105` live L3 multi-task traces), diagnosing and eliminating 23[src:evals/results/v1.1_fix_delta__20261213T084958Z.json#l3_truncated_subset.before_truncation_count] of `23` JSON output truncations (100.0%[src:evals/results/v1.1_fix_delta__20261213T084958Z.json#l3_truncated_subset.truncation_reduction_pct] reduction) and resolving a PostgreSQL `audit_log` concurrency lock race.
- Delivered reproducible benchmark and CI regression suites (`248` automated tests passing at 86.14%[src:reports/env/phase9_test_summary.json#coverage_percent] coverage) verified machine-wide before release.

---

## Version D — AI Security Focus

- Mapped every OWASP LLM Top 10 (`2026`) and Agentic Top 10 (`ASI01–ASI10`) risk to tested controls: 32[src:reports/security/mcp_suite_20261210T042854Z.json#summary.passed] / 32[src:reports/security/mcp_suite_20261210T042854Z.json#summary.total] adversarial MCP tests (manifest tampering, JWT `aud` replay, confused-deputy args) and 28[src:reports/security/agent_suite_20261210T054940Z.json#summary.passed] / 28[src:reports/security/agent_suite_20261210T054940Z.json#summary.total] agent security tests passing.
- Neutralized the agent lethal trifecta architecturally (`plan-before-read` Graph ordering, zero egress/write tools, `sanitize_output` stripping raw HTML, markdown exfil images, and canary prefixes) with trajectory tests confirming zero altered tool calls.
- Enforced defense-in-depth isolation (`pre-LIMIT` SQL ACLs + PostgreSQL `FORCE ROW LEVEL SECURITY` with pooled `set_config(..., true)` + post-retrieval verification), measuring 0[src:reports/security/phase3_canary_probes.json#leak_count] leaks across 1,080[src:reports/security/phase3_canary_probes.json#total_probes] canary probes (95% upper bound 0.00277[src:reports/security/phase3_canary_probes.json#zero_event_upper_bound_95]) and 30[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.rbac_attack_n] TEST RBAC attacks.
- Built tamper-evident SHA-256 `audit_log` chaining (`SECURITY DEFINER` Postgres trigger + `0009` advisory lock ordering verified across 3,634[src:reports/governance/v0.5_governance_summary.json#audit_chain.total_rows] audit rows) and automated `gitleaks` + `trivy` + SBOM CI gates.

---

## LinkedIn Project Summary (3 Lines)

Built a multi-tenant, permission-aware agentic RAG platform over live GDELT `2.0` world events and private demo enterprise policies using FastAPI, PostgreSQL `18` (`pgvector` `FORCE RLS`), LangGraph, stateless MCP `2026-07-28`, AG-UI SSE streaming, and OpenTelemetry. Every claim is verified deterministically against source IDs or abstained, backed by paired bootstrap/McNemar evaluations, `1,080`-probe zero-leak RBAC suites, and a container-ready GCP Terraform + GitHub Actions CI regression gate (`248` tests, `86.14%` coverage).

## Elevator Pitch (2 Sentences)

I built a governed AI event-intelligence analyst that answers geopolitical and policy questions across live GDELT streams and tenant-restricted documents without ever crossing tenant boundaries or fabricating uncited claims. Every architectural trade-off — hybrid FTS + cross-encoder retrieval, iterative HNSW scans, verify-then-stream timelines, semantic cache thresholds, and fail-closed fault handling — is benchmarked with confidence intervals and enforced automatically in CI.
