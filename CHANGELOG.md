# Changelog

All notable changes to `gdelt-intel-rag` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
