# Resume Bullets — `gdelt-intel-rag`

> **Strict Honesty Note (`§R3`):** All metrics below carry verified `` tags referencing immutable JSON artifacts in this repository (`scripts/claims.py strip docs/resume_bullets.md > docs/resume_bullets_clean.md`). Tenant data is synthetic (`demo tenants`); `L1`–`L3` evaluations and `DEV-004` pre-apply cloud validations are labeled honestly.

**Governed Agentic RAG Platform for Real-Time Event Intelligence** — Python `3.12`, FastAPI, PostgreSQL `18` + `pgvector`, LangGraph, MCP (`2026-07-28`), AG-UI, OpenTelemetry, Redis, Terraform, Google Cloud Run · `github.com/kov-b/gdelt-intel-rag`

---

## Version A — Applied AI / GenAI Engineer

- Raised retrieval `Recall@5` from 0.408 (`v0.1`) to 0.504 (`v0.2b`, paired `Hit@5` McNemar `p =` 0.002102) and `MRR@10` from 0.312 to 0.383 on a document-disjoint `210`-query benchmark by replacing dense search with permission-pre-filtered hybrid RRF (`k = 60`) and an ONNX cross-encoder reranker.
- Built a bounded LangGraph agent (`plan-before-read`, deterministic ID citation verifier, abstention gate) that lifted Rogan-Gladen faithfulness from 94.2% to 96.2% (`v0.3`) and abstention accuracy to 100.0% across `50` unanswerable/false-premise TEST probes while cutting cost to $0.50 / `1K` queries.
- Engineered an SQL-derived chronological timeline workflow with `±1` UTC day lag verification and progressive post-verification AG-UI streaming, reaching 1.0 chronological Kendall tau and 1.0 date accuracy across `30` TEST timelines.
- Validated a separate binary NLI faithfulness judge across `100` DEV labels (held-out `TPR` 1.000 / `TNR` 1.000) and integrated a `1,080`-probe CI regression gate blocking merges on RBAC leaks (`5` injected failures caught cleanly, [regression_gate_demo.json](reports/deploy/regression_gate_demo.json)).

---

## Version B — AI Platform / Backend / Cloud Engineer

- Engineered an async GDELT `2.0` ingestion pipeline (MD5-verified `15`-min slot ledger, idempotent upserts, CPU ONNX embeddings at 46.75 docs/s) distilling 291,812 raw rows into 2,958 Event Cards with 0.0 missing slots over 72.0 hours.
- Tuned PostgreSQL `18` + `pgvector` `0.8` HNSW (`hnsw.iterative_scan = relaxed_order`, `ef_search = 160`) with `FORCE ROW LEVEL SECURITY`, recovering selective `0.98%` filter `ANN Recall@20` from 0.5054 to 1.0000 at 2.69 ms `p50`.
- Implemented a partition-isolated Redis semantic cache (`float16` cosine `>=` 0.98, `0` near-miss false positives across 240 pairs) cutting `30%`-repeat query cost by 25.51% and load-tested to 50 concurrent simulated users (`4,800.0 ms` `p95`, 0.0 error rate).
- Packaged a hardened non-root multi-stage container (`UID 10001`, 1,228.8 MB OCI transfer, baked offline ONNX models, 3,151.11 ms `p50` container cold start) plus GCP Cloud Run/SQL Terraform IaC passing `fmt`, `validate`, `tflint`, and `trivy` (`0` HIGH/CRITICAL misconfigurations).
- Instrumented end-to-end OpenTelemetry spans (`W3C traceparent` over MCP `_meta`, prompt capture disabled) and verified `6` fault scenarios cleanly alongside cold `pg_dump` restore **RTO** of 3.472 s.

---

## Version C — Forward-Deployed / Solutions AI Engineer

- Delivered a governed event-intelligence copilot for risk analysts across synthetic demo tenants (`acme_corp`, `beta_bank`, `global_public`) with verified citations, chronological timelines (`date_accuracy =` 1.0), abstention accuracy of 100.0%, and an AG-UI streaming console.
- Built operational governance controls: GDPR document soft-delete invisibility in 8.77 ms, full Postgres + checkpoint purge in 54.03 ms, zero-downtime `kid` rotation, and dual-column embedding rollback (`Recall@5` delta +0.026923 rejected vs +20.537 MB overhead).
- Executed two rounds of structured error coding (`100` DEV L1/L2 traces + `105` live L3 multi-task traces), diagnosing and eliminating 23 of `23` JSON output truncations (100.0% reduction) and resolving a PostgreSQL `audit_log` concurrency lock race.
- Delivered reproducible benchmark and CI regression suites (`248` automated tests passing at 86.14% coverage) verified machine-wide before release.

---

## Version D — AI Security Focus

- Mapped every OWASP LLM Top 10 (`2026`) and Agentic Top 10 (`ASI01–ASI10`) risk to tested controls: 32 / 32 adversarial MCP tests (manifest tampering, JWT `aud` replay, confused-deputy args) and 28 / 28 agent security tests passing.
- Neutralized the agent lethal trifecta architecturally (`plan-before-read` Graph ordering, zero egress/write tools, `sanitize_output` stripping raw HTML, markdown exfil images, and canary prefixes) with trajectory tests confirming zero altered tool calls.
- Enforced defense-in-depth isolation (`pre-LIMIT` SQL ACLs + PostgreSQL `FORCE ROW LEVEL SECURITY` with pooled `set_config(..., true)` + post-retrieval verification), measuring 0 leaks across 1,080 canary probes (95% upper bound 0.00277) and 30 TEST RBAC attacks.
- Built tamper-evident SHA-256 `audit_log` chaining (`SECURITY DEFINER` Postgres trigger + `0009` advisory lock ordering verified across 3,634 audit rows) and automated `gitleaks` + `trivy` + SBOM CI gates.

---

## LinkedIn Project Summary (3 Lines)

Built a multi-tenant, permission-aware agentic RAG platform over live GDELT `2.0` world events and private demo enterprise policies using FastAPI, PostgreSQL `18` (`pgvector` `FORCE RLS`), LangGraph, stateless MCP `2026-07-28`, AG-UI SSE streaming, and OpenTelemetry. Every claim is verified deterministically against source IDs or abstained, backed by paired bootstrap/McNemar evaluations, `1,080`-probe zero-leak RBAC suites, and a container-ready GCP Terraform + GitHub Actions CI regression gate (`248` tests, `86.14%` coverage).

## Elevator Pitch (2 Sentences)

I built a governed AI event-intelligence analyst that answers geopolitical and policy questions across live GDELT streams and tenant-restricted documents without ever crossing tenant boundaries or fabricating uncited claims. Every architectural trade-off — hybrid FTS + cross-encoder retrieval, iterative HNSW scans, verify-then-stream timelines, semantic cache thresholds, and fail-closed fault handling — is benchmarked with confidence intervals and enforced automatically in CI.
