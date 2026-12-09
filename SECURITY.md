# Security Model & Invariants — `gdelt-intel-rag`

This document tracks the 13 non-negotiable security invariants (`S1`–`S13` from `docs/PROJECT_SPEC.md §S4`), their enforcing modules, and the automated tests that verify them. Threat modeling (STRIDE), lethal-trifecta analysis, data inventory, and OWASP LLM/Agentic mappings (`docs/security/owasp_control_map.md`) expand across Phases 1–7.

## Security Invariants Matrix

| ID | Invariant | Enforced By | Proven By (Tests) |
|---|---|---|---|
| **S1** | Identity comes only from a verified token: `tenant_id`, `role`, `user_id` are JWT claims checked for signature, `iss`, `aud`, `exp`, `nbf` | `src/gdelt_intel/auth/tokens.py` → frozen `RequestAuthContext` | `tests/security/test_auth_tokens.py` (8 tests: expired, `nbf`, `aud`, `iss`, signature, `alg=none`, HS256 confusion, claims, `/whoami` spoof) |
| **S2** | Authorisation at the index layer: the ACL predicate is inside SQL before ranking | `scripts/explain_plans.py` SQL templates; `retrieval/*.py` (Phase 2/3) | `tests/integration/test_rls_isolation.py::test_rls_backstop_no_where_clause_all_contexts` (+ `scripts/explain_plans.py`; `retrieval/*.py` in Phase 2/3) |
| **S3** | RLS backstop with transaction-local context; `app_reader` never has `BYPASSRLS` | `db/roles.sql`, `db/migrations/0001_init.sql`, `src/gdelt_intel/db/rls.py` | `tests/integration/test_health_and_roles.py::test_postgres_roles_and_vector_extension`, `tests/integration/test_rls_isolation.py::test_rls_backstop_no_where_clause_all_contexts`, `test_rls_missing_settings_and_pooled_connection_reuse` |
| **S4** | Auth context is out-of-band for tools: never in tool schemas, never visible to or produced by the model | Gateway token exchange; MCP server reads claims from its own bearer token | `test: pending` (Phase 4) |
| **S5** | Plan before reading untrusted content; retrieved text cannot add tool calls | `plan_tools` node runs before retrieval output is read | `test: pending` (Phase 5) |
| **S6** | Tools are allowlisted, read-only, typed, bounded, time-limited, size-capped, and audited | `mcp_server/policy.py` | `test: pending` (Phase 4) |
| **S7** | Semantic cache partitioned before similarity; evidence re-authorised on hit | `cache/semantic_cache.py` | `test: pending` (Phase 6) |
| **S8** | `artifact://` handles are tenant- and role-bound; unauthorized and missing handles return identical errors | `mcp_server/artifact_store.py` + RLS | `test: pending` (Phase 4) |
| **S9** | `LANGGRAPH_STRICT_MSGPACK=true`; checkpoint state holds primitives and IDs, not retrieved text | `agent/state.py`, `agent/graph.py` | `test: pending` (Phase 5) |
| **S10** | Telemetry never records prompts, retrieved text, PII, or secrets by default | `OTEL_CAPTURE_CONTENT=false` | `test: pending` (Phase 6) |
| **S11** | No secrets in code, git, images, or logs; no personal identifiers in git history | `.gitignore`, `.pre-commit-config.yaml`, `scripts/privacy_check.py`, `gitleaks` | `tests/unit/test_config.py::test_settings_masks_secrets`, `tests/unit/test_logging.py`, `tests/unit/test_tenant_docs.py::test_tenant_docs_manifest_and_canaries`, `scripts/privacy_check.py` (+ CI `gitleaks`) |
| **S12** | No model-generated SQL; only parameterised SQL templates | `db/pool.py`, `src/gdelt_intel/db/rls.py`, `src/gdelt_intel/ingestion/{loaders,slots}.py`, `mcp_server/tools.py` (Phase 4) | `tests/integration/test_rls_isolation.py::test_app_reader_cannot_mutate_and_writer_upsert_is_idempotent`, `tests/integration/test_migrate_and_ingestion_cli.py::test_migrations_slot_ledger_and_cli_backfill_roundtrip` (+ `mcp_server` in Phase 4) |
| **S13** | No egress or write tools exposed to the model; output rendered as plain text; remote images/links stripped | Tool allowlist, `agent/sanitize.py`, `web/index.html` (`textContent`) | `test: pending` (Phase 5) |
