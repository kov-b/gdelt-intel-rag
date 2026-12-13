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
- Mapped OWASP LLM Top 10 (`2026`) and Agentic Top 10 (`ASI01–ASI10`) controls across stateless MCP `2026-07-28` and LangGraph safety tests: 32 / 32 MCP security tests and 28 / 28 agent security tests passing.
- Built a hardened non-root multi-stage container (`UID 10001`, 1,228.8 MB OCI transfer, baked offline ONNX models, 3,151.11 ms `p50` local cold start), Cloud Run-ready Terraform IaC passing `fmt`/`validate`/`tflint`/`trivy`, and automated CI regression gates (`248` v1 tests at 86.14% coverage, `gitleaks`, `trivy`, SBOM, [regression_gate_demo.json](reports/deploy/regression_gate_demo.json)).
