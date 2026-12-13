# Resume Bullets — `gdelt-intel-rag`

> **Under revision for `v2.0-base`:** All pre-audit `v1.x` claims withdrawn in [docs/AUDIT_v2.md](docs/AUDIT_v2.md) `§6` (`DEV-006`) have been removed below. Only pre-audit engineering/systems findings that survive `§6` are retained here until `v2.0-base` human-validated benchmarks complete (`scripts/claims.py strip docs/resume_bullets.md > docs/resume_bullets_clean.md`).

**Governed Agentic RAG Platform for Real-Time Event Intelligence** — Python `3.12`, FastAPI, PostgreSQL `18` + `pgvector`, LangGraph, MCP (`2026-07-28`), AG-UI, OpenTelemetry, Redis, Cloud Run-ready Terraform IaC · `github.com/kov-b/gdelt-intel-rag`

---

## Surviving Pre-Audit Bullets (`AUDIT_v2.md §6`)

### Isolation, Retrieval Storage & Governance

- Enforced multi-tenant database isolation (`pre-LIMIT` SQL ACL predicates + PostgreSQL `FORCE ROW LEVEL SECURITY` with transaction-local `set_config(..., true)` on least-privilege `app_reader`), measuring 0[src:reports/security/phase3_canary_probes.json#leak_count] leaks across 1,080[src:reports/security/phase3_canary_probes.json#total_probes] canary probes (95% upper bound 0.00277[src:reports/security/phase3_canary_probes.json#zero_event_upper_bound_95]) and 30[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.rbac_attack_n] TEST RBAC attack queries.
- Tuned PostgreSQL `18` + `pgvector` `0.8` HNSW (`hnsw.iterative_scan = relaxed_order`, `ef_search = 160`) under `FORCE ROW LEVEL SECURITY`, recovering selective `0.98%` filter `ANN Recall@20` from 0.5054[src:reports/retrieval/phase3_ann_sweep.json#points[8].ann_recall_at_20] to 1.0000[src:reports/retrieval/phase3_ann_sweep.json#points[12].ann_recall_at_20] at 2.69 ms[src:reports/retrieval/phase3_ann_sweep.json#points[12].p50_ms] `p50`.
- Built tamper-evident SHA-256 `audit_log` chaining (`SECURITY DEFINER` Postgres trigger + `0009` advisory lock ordering verified across 3,634[src:reports/governance/v0.5_governance_summary.json#audit_chain.total_rows] audit rows), GDPR soft-delete invisibility in 8.77 ms[src:reports/governance/v0.5_governance_summary.json#deletion_sla.delete_to_invisible_ms], full purge in 54.03 ms[src:reports/governance/v0.5_governance_summary.json#deletion_sla.hard_delete_ms], and cold `pg_dump` restore **RTO** of 3.472 s[src:reports/governance/restore_drill_20261213T043809Z.json#rto_sec].

### Ingestion, Security Suites & CI Gates

- Engineered an async GDELT `2.0` ingestion pipeline (MD5-verified `15`-min slot ledger, idempotent upserts, CPU ONNX embeddings at 46.75[src:reports/ingest/phase1_backfill_72h.json#embed_throughput_docs_per_sec] docs/s) distilling 291,812[src:reports/ingest/phase1_backfill_72h.json#funnel.rows_parsed] raw rows into 2,958[src:reports/ingest/phase1_backfill_72h.json#funnel.selected] Event Cards with 0.0[src:reports/freshness/freshness_slo_20261213T083734Z.json#contiguous_slot_window.missing_slot_rate] missing slots over 72.0[src:reports/freshness/freshness_slo_20261213T083734Z.json#window_hours] hours.
- Mapped OWASP LLM Top 10 (`2026`) and Agentic Top 10 (`ASI01–ASI10`) controls across stateless MCP `2026-07-28` and LangGraph safety tests: 32[src:reports/security/mcp_suite_20261210T042854Z.json#summary.passed] / 32[src:reports/security/mcp_suite_20261210T042854Z.json#summary.total] MCP security tests and 28[src:reports/security/agent_suite_20261210T054940Z.json#summary.passed] / 28[src:reports/security/agent_suite_20261210T054940Z.json#summary.total] agent security tests passing.
- Built a hardened non-root multi-stage container (`UID 10001`, 1,228.8[src:reports/deploy/image_20261213T074352Z.json#compressed_content_mb] MB OCI transfer, baked offline ONNX models, 3,151.11 ms[src:reports/deploy/container_smoke_20261213T074805Z.json#cold_start.latency_ms.p50] `p50` local cold start), Cloud Run-ready Terraform IaC passing `fmt`/`validate`/`tflint`/`trivy`, and automated CI regression gates (`248` v1 tests at 86.14%[src:reports/env/phase9_test_summary.json#coverage_percent] coverage, `gitleaks`, `trivy`, SBOM, [regression_gate_demo.json](reports/deploy/regression_gate_demo.json)).
