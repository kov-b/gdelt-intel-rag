# ADR-001: Technology Stack Baseline (Phase 0)

- **Status:** proposed
- **Date / author:** 2026-12-09 · kov

## Context and constraints
Phase 0 establishes the runtime, storage, authentication, and verification foundation for `gdelt-intel-rag`. Hardware and budget constraints require:
- Local development within `<= 3 GB` active RAM for application and data containers.
- CPU-only execution (no PyTorch/CUDA runtime dependencies).
- Strict async I/O on request paths, strict static typing (`mypy --strict`), and least-privilege PostgreSQL roles prepared for Row-Level Security (`RLS`).

## Decision drivers and non-goals
- Pin a reproducible Python 3.12+ toolchain managed exclusively with `uv`.
- Enforce security invariants (`S1`, `S3`, `S11`) from day one rather than retrofitting JWT auth or database role separation later.
- Non-goal in Phase 0: installing or scaffolding Phase 1–9 ML/agent libraries (`fastembed`, `google-genai`, `langgraph`, `opentelemetry-*`) prior to the phases that justify them.

## Options considered (with measurements and src tags where empirical)
1. **Python 3.12 + `uv` + FastAPI + `psycopg` 3 async pool + `pgvector/pgvector:pg18` + `redis:7-alpine`:**
   - Single async PostgreSQL driver (`psycopg[binary,pool]`) compatible with raw parameterised SQL, pgvector, and future `langgraph-checkpoint-postgres`.
   - Exact resolved versions, container digests, and idle memory measurements will be recorded in `reports/env/phase0_env.json` and `reports/env/phase0_container_stats.json` upon completing Steps 0.4 and 0.8.
2. **ORM-based stack (SQLAlchemy + asyncpg) + separate vector store:**
   - Rejected: obscures exact SQL ACL predicates (`S2`), splits transactional integrity across stores, and complicates `set_config(..., true)` transaction-local RLS auditing (`S3`).
3. **HS256 symmetric JWTs instead of ES256 asymmetric JWTs:**
   - Rejected: symmetric secrets shared between API and downstream MCP servers weaken boundary isolation; ES256 with JWKS `kid` lookup enables safe key rotation (`Phase 7`) and public-key verification without sharing signing keys.

## Chosen option and rationale
Adopt the §S8 baseline stack incrementally per phase, starting in Phase 0 with:
- **Runtime & tooling:** Python 3.12 via `uv`, `ruff`, `mypy --strict`, `pytest` + `pytest-asyncio` + `pytest-cov`.
- **Web & validation:** `fastapi`, `uvicorn[standard]`, `pydantic` v2, `pydantic-settings`, `orjson`, `structlog`.
- **Data & auth:** `psycopg[binary,pool]`, `redis`, `httpx`, `pyjwt[crypto]` (ES256 + JWKS).
- **Local containers:** `pgvector/pgvector:pg18` (with `pg17` fallback if required) and `redis:7-alpine`.

*(Exact pinned versions and container RAM measurements will be linked here with `[src:...]` tags in Step 0.8.)*

## Security and privacy consequences
- `pyjwt[crypto]` configured strictly for `ES256` with `iss`, `aud`, `exp`, `nbf`, and JWKS `kid` lookup mitigates `alg=none` and HS/RS algorithm-confusion attacks (`S1`).
- Least-privilege Postgres roles (`app_owner`, `app_writer`, `app_reader`, `app_checkpoint`, `app_auditor`, `app_maint`) ensure `app_reader` cannot bypass RLS or own tables (`S3`).

## Reliability and performance consequences
- Async `psycopg_pool.AsyncConnectionPool` and `redis.asyncio` avoid blocking the FastAPI event loop; `/health` checks enforce 1 s per-dependency timeouts.

## Cost and operational consequences
- All Phase 0 components run locally at `$0` cloud cost and low RAM footprint.

## Reversibility and migration path
- `uv.lock` and `docker-compose.yml` isolate dependency and container pins. Upgrading Python or Postgres major versions requires a migration test and updating `ADR-001` (or superseding it).

## Validation plan and evidence
- `reports/env/phase0_env.json` (Step 0.8), `reports/env/phase0_container_stats.json` (Step 0.4), `reports/env/phase0_smoke.json` (Step 0.7), and passing `make gate P=0`.

## Revisit trigger and owner
- **Trigger:** Dependency incompatibility, `pgvector/pgvector:pg18` availability issue on `arm64`, or Phase 8 Cloud Run packaging review.
- **Owner:** Project maintainer (`kov`).
