# ADR-011: Thread Ownership, Role-Aware History, Fail-Closed Citation ACLs & Non-Chained Auth Failures

- **Status:** Accepted (`Phase Z1`, `2026-12-13`)
- **Context:** The independent code audit ([docs/AUDIT_v2.md](docs/AUDIT_v2.md) `A1`–`A2`, `N12`, `N14`–`N19`) identified four authorization/governance gaps across multi-turn resume, MCP tool metadata, artifact ownership, and unauthenticated DoS serialization.

## Decisions

1. **Server-Issued UUIDv4 `threads` Table with Owner-Bound `FORCE RLS` (`S14`, `Z1.1`):**
   - Migration `db/migrations/0010_threads.sql` introduces `threads(thread_id uuid pk, tenant_id, user_hash, created_role, created_at, last_used_at, deleted_at)` with `FORCE ROW LEVEL SECURITY` scoped by BOTH `app.tenant_id` AND `app.user_hash` (`compute_owner_user_hash` = SHA-256 of `"{tenant_id}:{user_id}"`, set transaction-locally in `tenant_tx`).
   - `/query` and `/stream` mint `UUIDv4` thread IDs server-side when omitted and reject any client-supplied `thread_id` lacking a matching active row under owner RLS with an identical HTTP `404 Thread not found` (eliminating cross-user IDOR and existence/tenant enumeration oracles).

2. **Server-Side Role-Aware Turn Filtering & Deletion Propagation (`Z1.2`, `Z1.3`):**
   - `finalize_node` records `{role_at_time, max_evidence_role, cited_chunk_ids}` on each assistant and paired user turn in `recent_turns`, and `compaction.py` carries `max_evidence_role` + `cited_chunk_ids` into `history_summary`.
   - On resume in `api/main.py`, `filter_turns_for_role` and `filter_history_summary_for_role` strip prior turns/summaries exceeding the caller's **current** `allowed_roles(ctx.role)` (preventing `restricted -> public` downgrade leaks).
   - `soft_delete_document` calls `purge_deleted_chunks_from_checkpoints` (`governance/lifecycle.py`) to scrub checkpointed turns and summaries referencing deleted `chunk_ids` via `saver.adelete_thread` / `aput`.

3. **Out-of-Band MCP ACL Metadata & Fail-Closed `is_chunk_authorized` (`S15`, `Z1.4`, `Z1.5`):**
   - `HybridSearchItem` returns non-secret `tenant_id`, `access_role`, and `source_uri` in tool outputs (`config/tools.lock.json` updated), capped at `top_k <= 20` (`MCP_MAX_TOP_K`).
   - `generate_cited_answer_node` continues excluding `tenant_id` and `access_role` from LLM prompt context, while `nodes.py` stops inventing fallback tenant/role values and `is_chunk_authorized` fails closed (`False`) when either field is missing or empty.

4. **Governance & Key Rotation Hardening (`Z1.8 N14–N19`):**
   - `TokenVerifier` (`auth/tokens.py`) reloads `jwks.json` once per `30 s` cooldown under a lock on unknown `kid`.
   - Invalid JSON-RPC (`400`) and unauthenticated (`401`) MCP requests log to rate-limited, non-chained `auth_failures` rather than the global advisory-locked `audit_log`, and both MCP (`trace_id`) and AG-UI (`run_id`) return generic error messages instead of raw exceptions.
   - `artifacts` enforces `owner_user_hash = app.user_hash` (unless `shared = true`) in both SQL and `FORCE RLS`; `retention.py` uses `HAVING MAX(created_at) < cutoff`; `tenants.py` deletes via `threads` and `LIKE ... ESCAPE '\\'`.
