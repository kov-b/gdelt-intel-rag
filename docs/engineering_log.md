# Engineering Log — `gdelt-intel-rag`

This log records one structured entry per completed phase (`Entry #01`, `Entry #02`, …), following `docs/templates/engineering_log_entry.md`.

**Numbering convention:**
- Entry numbers are zero-padded two-digit integers (`#01` for Phase 0, `#02` for Phase 1, …, `#11` for Phase 10).
- Every quantitative metric in any entry carries a `[src:...]` tag verified by `scripts/claims.py verify`.

---

## Entry #01 — Phase 0: Scoping, foundation and evidence system
**Date:** 2026-12-09 · **Version:** v0.0.1 · **Branch/commit:** phase-0-foundation@b376299 · **Corpus snapshot:** n/a (Phase 1) · **Trace level:** n/a (foundation)

### 1. Context and why this phase exists
Before ingesting GDELT events or invoking any LLM, `gdelt-intel-rag` requires two foundational guarantees: (1) caller identity (`tenant_id`, `role`, `user_id`) comes strictly from cryptographically verified bearer tokens rather than request bodies or model output (`S1`), and (2) every metric written anywhere in documentation is machine-verified against committed JSON artifacts (`AGENTS.md §3`). Phase 0 delivers the runnable API skeleton, least-privilege database roles prepared for PostgreSQL Row-Level Security (`RLS`), the zero-fabrication claims verifier, and continuous integration.

### 2. Baseline / problem observed (exact symptom, metric, failing example)
Starting from an empty workspace with only the specification playbook and starter-kit contract:
- No runtime, database roles, JWT verifier, health endpoints, CI checks, or claims verifier existed.
- Three concrete pitfalls surfaced during implementation and were caught by automated checks:
  1. `pgvector/pgvector:pg18` uses `/var/lib/postgresql` (with `PGDATA=/var/lib/postgresql/18/docker`) rather than `/var/lib/postgresql/data`, and `psql` variable interpolation (`:'password'`) is skipped inside `$$...$$` PL/pgSQL dollar-quoted blocks.
  2. `scripts/claims.py` initially matched `[src:...]` tags with `[^\]]+`, which truncated JSON paths containing array brackets like `containers[0].mem_mib`.
  3. GitHub Actions CI run `48218945605` caught `test_settings_loads_defaults_and_parses_tools` asserting `app_env == "local"` while the CI job set `APP_ENV=ci` in the process environment.

### 3. Root-cause diagnosis (evidence: EXPLAIN ANALYZE, traces, error slices, profiles)
- Inspected `docker image inspect pgvector/pgvector:pg18` to verify `Config.Volumes` and `PGDATA` before writing `docker-compose.yml`.
- Reproduced the `claims.py` `[0]` path parse error on `docs/worklog/phase-00.md` and traced it to `[^\]]+` stopping on the first closing bracket inside `[0]`.
- Inspected `gh run view 48218945605 --log-failed` to isolate the single CI failure (`tests/unit/test_config.py:14`) while all Postgres, Redis, ruff, mypy, security, and integration checks passed.

### 4. Inputs (data sources and volumes, configuration, versions)
- **Runtime:** Python `3.12.4`, `uv 0.13.1`, 51 [src:reports/env/phase0_env.json#resolved_package_count] locked packages (`fastapi 0.166.0`, `pydantic 2.14.4`, `pydantic-settings 2.16.4`, `psycopg 3.3.10`, `psycopg-pool 3.3.4`, `redis 8.2.0`, `pyjwt 2.15.1`, `cryptography 51.0.1`, `structlog 26.1.0`, `ruff 0.17.6`, `mypy 2.4.1`, `pytest 9.2.0`).
- **Host / Containers:** `Darwin 27.2.0` (`arm64`, Apple M3, 8.0 [src:reports/env/phase0_env.json#ram_gb] GB RAM), `pgvector/pgvector:pg18` (715.67 [src:reports/env/phase0_env.json#docker_images[0].size_mb] MB), `redis:7-alpine` (58.77 [src:reports/env/phase0_env.json#docker_images[1].size_mb] MB).
- **Config:** `.env.example` copied locally to `.env` (gitignored); ES256 keypair generated into `.secrets/` (gitignored).

### 5. Engineering change implemented (files, parameters, security guards — and why each)
- **Contract & privacy guard:** Materialized `AGENTS.md`, `.agents/workflows/*.md`, `docs/templates/*.md`, `docs/progress.md`, `docs/scoping.md`, `docs/architecture.md`, `SECURITY.md`, `ADR-000`, `ADR-001`, and `scripts/privacy_check.py` (blocks personal identifiers and non-allowed email domains across working files and full `git log`).
- **Least-privilege DB & async pools (`db/roles.sql`, `db/init_db.sh`, `src/gdelt_intel/db/pool.py`):** Created `app_owner`, `app_writer`, `app_reader`, `app_checkpoint`, `app_auditor` (`NOBYPASSRLS`) and `app_maint` (`BYPASSRLS`, offline scripts only), with `gdelt_rag_live` and `gdelt_rag_eval` (`vector` extension enabled). Opened separate async `reader` and `writer` pools strictly inside FastAPI lifespan with `statement_timeout=3000 ms`.
- **ES256 identity & API (`src/gdelt_intel/auth/{context,tokens}.py`, `src/gdelt_intel/api/main.py`, `scripts/mint_token.py`):** Verified `ES256` JWTs by `kid` lookup in JWKS, checking `iss`, `aud`, `exp`, `nbf` (leeway `30 s`), and required claims; rejected `alg=none` and HS256 public-key confusion; exposed `/health` (1 s concurrent Postgres/Redis probes, zero DSN leakage) and `/whoami` (ignores query/body `tenant_id`).
- **Evidence tooling & CI (`scripts/claims.py`, `scripts/build_ledger.py`, `scripts/gates/phase_0.sh`, `.github/workflows/ci.yml`):** Implemented `verify`, `lint`, `strip` with `ROUND_HALF_UP` precision checking; auto-built `docs/metrics_ledger.md`; added SHA-pinned CI workflow with Postgres/Redis service containers, `gitleaks`, and `pip-audit`.

### 6. Outputs and artifacts (paths)
- Source package: `src/gdelt_intel/{config,logging}.py`, `auth/{context,tokens}.py`, `db/pool.py`, `api/main.py`
- Scripts & gate: `scripts/{privacy_check,mint_token,claims,build_ledger,env_snapshot,record_container_stats,record_test_summary}.py`, `scripts/gates/phase_0.sh`
- Evidence JSONs: `reports/env/phase0_container_stats.json`, `reports/env/phase0_smoke.json`, `reports/env/phase0_env.json`, `reports/env/phase0_test_summary.json`
- Docs: `docs/scoping.md`, `docs/architecture.md`, `SECURITY.md`, `docs/adr/ADR-000-*.md`, `docs/adr/ADR-001-*.md`, `docs/metrics_ledger.md`, `docs/worklog/phase-00.md`, `docs/learning/phase-00-foundation-and-evidence.md`

### 7. Measured results: before → after
| Metric | Before | After | Δ | 95% CI | n | Source |
|---|---|---|---|---|---|---|
| Automated tests passing | 0 | 39 [src:reports/env/phase0_test_summary.json#tests_passed] | — | — | 39 | `reports/env/phase0_test_summary.json#tests_passed` |
| `src/gdelt_intel` coverage | 0% | 94.02% [src:reports/env/phase0_test_summary.json#coverage_ratio] | — | — | 364 stmts | `reports/env/phase0_test_summary.json#coverage_ratio` |
| Idle container RAM (Postgres + Redis) | — | 39.88 [src:reports/env/phase0_container_stats.json#total_idle_ram_mib] MiB | — | — | 2 containers | `reports/env/phase0_container_stats.json#total_idle_ram_mib` |
| `/health` smoke status / latency | — | 200 [src:reports/env/phase0_smoke.json#health_status_code] / 27.03 ms [src:reports/env/phase0_smoke.json#health_latency_ms] | — | — | 1 | `reports/env/phase0_smoke.json#health_latency_ms` |
| `/whoami` (valid JWT) status / latency | — | 200 [src:reports/env/phase0_smoke.json#whoami_auth_status_code] / 34.88 ms [src:reports/env/phase0_smoke.json#whoami_latency_ms] | — | — | 1 | `reports/env/phase0_smoke.json#whoami_latency_ms` |
| `/whoami` (no token) status | — | 401 [src:reports/env/phase0_smoke.json#whoami_unauth_status_code] | — | — | 1 | `reports/env/phase0_smoke.json#whoami_unauth_status_code` |

### 8. Difficulties and how I resolved them
- **PostgreSQL 18 volume & `psql` variable substitution:** Verified container `PGDATA` via `docker image inspect` and switched `db/roles.sql` from `DO $$...$$` to `SELECT format(...) \gexec` so password variables from `db/init_db.sh` interpolate reliably.
- **`structlog.get_logger(logger=...)` collision:** Renamed the bound key to `component=name` after `test_health_and_roles.py` exposed `TypeError: wrap_logger() got multiple values for argument 'logger'`.
- **Indexed JSON paths in `claims.py`:** Fixed `[^\]]+` regex truncation on `containers[0].mem_mib` by matching `(?:[^\[\]]|\[\d+\])+`.
- **CI `APP_ENV=ci` override:** Cleared `APP_ENV` via `monkeypatch.delenv` in `test_settings_loads_defaults_and_parses_tools` so default-value tests are environment-independent.

### 9. Decisions and alternatives rejected
- **ADR-000:** Chose repository-native Markdown ADRs over wiki/inline prose for versioned PR review and claims verification.
- **ADR-001:** Chose `psycopg` 3 async pools + raw parameterised SQL over an ORM, and ES256 asymmetric JWTs with JWKS `kid` lookup over symmetric HS256 tokens.

### 10. Trade-offs, risks and limitations (honest)
- No retrieval, GDELT ingestion, RLS row policies, or LLM integration exists yet (all scoped to Phases 1–2).
- `db/roles.sql` currently relies on local `.env` passwords for development; Phase 8 moves all secrets to GCP Secret Manager.
- `tests/integration/test_health_and_roles.py` tests Redis 503 degradation by pointing a real `create_app()` lifespan at an unused localhost port (`6399`) rather than stopping the shared Docker container, keeping local and CI service-container runs identical.

### 11. 100× scale evolution (what breaks at 50M documents / 500 tenants and the plan)
- A single-file local JWKS (`auth_jwks_path`) and local `mint_token.py` do not support multi-region identity issuance; at scale, replace local key loading with an OIDC/JWKS HTTP cache with `kid` rotation and short TTLs, and place PgBouncer (transaction pooling, compatible with transaction-local `set_config(..., true)`) in front of PostgreSQL.

### 12. What I learned
- `claims.py` ignores inline code spans by design, so putting `[src:...]`-tagged numbers inside backticks silently bypasses verification; keep measured numbers plain in Markdown.
- Testing CI early against real GitHub Actions service containers caught environment assumptions (`APP_ENV=ci`) that local `.env` runs masked.

### 13. 30-second interview soundbite
When bootstrapping a multi-tenant AI platform, the two mistakes hardest to retrofit are trusting caller-supplied tenant IDs and reporting unverified metrics. In Phase 0, I enforced ES256 JWKS verification into a frozen `RequestAuthContext`, separated least-privilege Postgres roles (`app_reader` without `BYPASSRLS`), and built a zero-fabrication CLI (`claims.py`) that fails CI if any Markdown metric diverges from committed JSON results.

### 14. Resume-bullet candidates (XYZ form, every number src-tagged)
- Built a zero-fabrication evidence verifier (`claims.py`) and SHA-pinned GitHub Actions CI pipeline covering strict `mypy`, `ruff`, secret/privacy scanning, and 39 [src:reports/env/phase0_test_summary.json#tests_passed] automated tests at 94.02% [src:reports/env/phase0_test_summary.json#coverage_ratio] coverage.
- Established out-of-band ES256 JWT identity verification and least-privilege PostgreSQL + Redis containers running in 39.88 [src:reports/env/phase0_container_stats.json#total_idle_ram_mib] MiB idle RAM with sub-40 ms `/health` (27.03 ms [src:reports/env/phase0_smoke.json#health_latency_ms]) and `/whoami` (34.88 ms [src:reports/env/phase0_smoke.json#whoami_latency_ms]) smoke checks.

### 15. Next steps and open questions
- **Human tasks:** Review and confirm `docs/scoping.md` (`HUMAN: confirm` sections), promote `ADR-000` and `ADR-001` from `proposed` to `accepted` if satisfied, verify `make gate P=0` independently, merge `phase-0-foundation` into `main`, and tag `phase-0-done`.
- **Next phase:** Phase 1 — GDELT 2.0 ingestion, reference mappings, schema migrations, RLS policies, HNSW/GIN `EXPLAIN` verification, and frozen evaluation snapshot.
