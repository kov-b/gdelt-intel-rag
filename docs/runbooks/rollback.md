# Rollback Runbook — `gdelt-intel-rag`

## 1. Zero-Downtime Embedding Model Rollback (`v2` -> `v1`)

1. Set `EMBEDDING_INDEX_VERSION=v1` in runtime configuration (`.env` or Cloud Run env vars; `src/gdelt_intel/mcp_server/app.py` switches immediately from `embedding_v2` / `BAAI/bge-base-en-v1.5` back to `embedding` / `BAAI/bge-small-en-v1.5`).
2. Bump Redis cache epochs across active tenants (or flush `sc:v1:*`) if prompt/model behavior affects cached payloads.
3. Restart API & MCP services and verify `POST /query` retrieves cleanly against `idx_chunks_embedding_hnsw`.

> **Rule (`ADR-008`):** Never drop `chunks.embedding` or `idx_chunks_embedding_hnsw` until after shadow verification AND soak period complete; retaining `v1` columns guarantees instantaneous flag rollback.

## 2. Application Code / Container Release Rollback

1. Identify last healthy release tag (`git tag --list 'phase-*'` — e.g., `phase-6-done` / `phase-7-done`).
2. Check out previous tagged revision or re-point Cloud Run traffic `100%` to prior revision.
3. Flush semantic cache partitions in Redis (`sc:v1:*`) if schema or `Answer` format changed between versions.
4. Run smoke checks (`/health`, `/whoami`, one `/query`, `scripts/verify_audit_chain.py`).

## 3. Schema Migration Rollback Caution

- All Phase 1–7 SQL migrations (`0001`–`0008`) are **additive and forward-compatible** (`ADD COLUMN IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`). Prefer rolling application code backward first rather than destructive `DROP COLUMN` operations while old containers are still serving.
