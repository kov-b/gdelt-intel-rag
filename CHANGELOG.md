# Changelog

All notable changes to `gdelt-intel-rag` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.0.2] - 2026-12-09 (Phase 1)
### Added
- Official GDELT 2.0 reference lookups (`data/reference/cameo_events.json` with `310` CAMEO codes, `data/reference/countries.json` with `246` FIPS→ISO2 mappings) via `scripts/build_reference_data.py` and `gdelt_intel.ingestion.reference`.
- PostgreSQL 18 + pgvector schema migrations (`db/migrations/0001_init.sql`, `0002_maint_sequence_grant.sql`), transaction-local `FORCE ROW LEVEL SECURITY` (`gdelt_intel.db.rls.tenant_tx`), and idempotent migration CLI (`gdelt_intel.db.migrate`).
- Resilient GDELT 15-minute feed fetcher and zip/CSV parsers (`slots.py`, `gdelt_fetcher.py`, `parsers.py`) with MD5 checks, backoff+jitter, `ingestion_slots` ledger, and bad-row quarantine.
- Deterministic Event Card renderer (`cards.py`, `render_version="card_v1"`), two-stage deduplication (`GLOBALEVENTID` + content SHA-256), and round-robin country stratification (`untrusted_text=true`).
- `315` deterministic synthetic tenant documents across `acme_corp`, `beta_bank`, and `test_adversarial` (`scripts/generate_tenant_docs.py`, `data/tenant_docs/manifest.json`), including `30` restricted docs with unique facts and `CNRY-<tenant>-<8 hex>` canary tokens.
- Token-aware chunker (`chunker.py`), CPU-only ONNX `fastembed` embedder (`embedder.py`, `BAAI/bge-small-en-v1.5`), batched idempotent loaders (`loaders.py`, `tenant_docs.py`), off-by-default BigQuery archival stub (`bigquery_loader.py`), and `gdelt_intel.ingestion.cli`.
- RLS isolation integration tests (`test_rls_isolation.py`), HNSW/GIN `EXPLAIN (ANALYZE, BUFFERS)` verifier (`scripts/explain_plans.py`), frozen snapshot tooling (`scripts/snapshot.py` creating & restoring `snap_20261209`), and Phase 1 gate (`scripts/gates/phase_1.sh`).
- `ADR-002`, updated `SECURITY.md` (`S2`, `S3`, `S11`, `S12`), `docs/data_card.md`, Engineering Log Entry #02, and Phase 1 Learning Note.

## [0.0.1] - 2026-12-09 (Phase 0)
### Added
- Engineering, security, and evidence contract (`AGENTS.md`, `.agents/workflows/*`, `docs/templates/*`).
- Repository privacy guard (`scripts/privacy_check.py`) and pre-commit hooks (`.pre-commit-config.yaml`).
- Scoping note (`docs/scoping.md`), architecture diagrams (`docs/architecture.md`), `SECURITY.md` invariants matrix, `ADR-000`, and `ADR-001`.
- `uv` Python 3.12 project (`pyproject.toml`, `uv.lock`, `Makefile`) with strict `ruff`, `mypy --strict`, and `pytest` coverage gates.
- Docker Compose stack (`pgvector/pgvector:pg18`, `redis:7-alpine`) and least-privilege PostgreSQL roles (`db/roles.sql`, `db/init_db.sh`).
- Typed `Settings`, structured JSON `structlog` logging with redaction, ES256 JWT `TokenVerifier` + `RequestAuthContext`, lifespan-managed `DatabasePools`, and FastAPI `/health` + `/whoami` endpoints.
- Machine-verified claims CLI (`scripts/claims.py`), metrics ledger builder (`scripts/build_ledger.py`), environment/test snapshot scripts, Phase 0 gate (`scripts/gates/phase_0.sh`), and SHA-pinned GitHub Actions CI (`.github/workflows/ci.yml`).
- Engineering Log Entry #01 and Phase 0 Learning Note.
