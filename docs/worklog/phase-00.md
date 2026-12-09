# Phase 0 Worklog — Scoping, Foundation & Evidence System

### Step 0.1 — Contract and docs skeleton · 2026-12-09 02:53 UTC · commit f785044
- **Why:** Establish the engineering, security, and evidence contract (`AGENTS.md`, workflows, templates), privacy guardrails, and the remote repository before any application code or metrics exist (§P0.1).
- **What I did:**
  - Extracted the starter kit (`AGENTS.md`, `.env.example`, `.agents/workflows/*.md`, `docs/templates/*.md`, `docs/progress.md`, `docs/PROJECT_SPEC.md`) into the repository root and verified parity with `docs/PROJECT_SPEC.md` Part 2.
  - Created `CLAUDE.md -> AGENTS.md` symlink, `.gitignore`, `.pre-commit-config.yaml`, `scripts/privacy_check.py`, `CHANGELOG.md`, `docs/engineering_log.md`, `docs/debug_journal.md`, `docs/deviations.md`, `evals/results/README.md`, and directory placeholders.
  - Initialized Git (`main`) with local `kov` / `333567133+kov-b@users.noreply.github.com` config, verified zero privacy violations via `scripts/privacy_check.py`, created public GitHub repo `kov-b/gdelt-intel-rag`, pushed `main`, and branched `phase-0-foundation`.
- **Inputs:** `gdelt-intel-rag-starter-kit.zip` (20 files extracted; `KIT_README.md` omitted per `§S9`), `docs/PROJECT_SPEC.md` Part 2 (`§B1–§B5`).
- **Outputs:** `AGENTS.md`, `CLAUDE.md`, `.gitignore`, `.pre-commit-config.yaml`, `scripts/privacy_check.py`, `.agents/workflows/*.md`, `docs/templates/*.md`, `docs/progress.md`, `docs/engineering_log.md`, `docs/debug_journal.md`, `docs/deviations.md`, `CHANGELOG.md`, `evals/results/README.md`, public GitHub repository `https://github.com/kov-b/gdelt-intel-rag`.
- **Results:** `scripts/privacy_check.py` passed (`34` candidate files scanned, `0` violations).
- **How much / how fast:** Initial bootstrap commit `f785044` (`34` files, `3,297` insertions).
- **Difficulties:** none.
- **Decisions:** Added `scripts/privacy_check.py` as a local pre-commit check and CI gate (ahead of Step 0.7) to guarantee zero personal identifiers or personal emails enter git history or GitHub.
- **Next:** Draft `docs/scoping.md`, `docs/architecture.md`, `SECURITY.md`, `ADR-000`, and `ADR-001` in Step 0.2.

### Step 0.2 — Scoping and architecture drafts · 2026-12-09 02:56 UTC · commit pending
- **Why:** Establish product scope, persona, trust boundaries, security invariant placeholders, and initial ADRs prior to writing application code (§P0.2).
- **What I did:**
  - Created `docs/scoping.md` (persona, 5 core use cases, non-goals, risks, launch criteria, and `claims:ignore`-wrapped `§M2` target hypotheses marked `HUMAN: confirm`).
  - Created `docs/architecture.md` with Mermaid context and container diagrams, trust boundaries TB1–TB4, and the MCP / AG-UI / A2A protocol boundary table.
  - Created `SECURITY.md` stub mapping invariants `S1`–`S13` with `test: pending` placeholders.
  - Created `docs/adr/ADR-000-record-architecture-decisions.md` and `docs/adr/ADR-001-stack-baseline.md` (to be enriched with pinned versions in Step 0.8).
- **Inputs:** `docs/PROJECT_SPEC.md` (`§S1`, `§S2`, `§S4`, `§S8`, `§M2`).
- **Outputs:** `docs/scoping.md`, `docs/architecture.md`, `SECURITY.md`, `docs/adr/ADR-000-record-architecture-decisions.md`, `docs/adr/ADR-001-stack-baseline.md`.
- **Results:** `scripts/privacy_check.py` passed; no numeric measurement claims added yet (`§M2` targets marked inside `claims:ignore`).
- **How much / how fast:** 5 documentation artifacts created cleanly.
- **Difficulties:** none.
- **Decisions:** Marked both `ADR-000` and `ADR-001` as `proposed` per `.agents/workflows/adr.md` so the human reviewer promotes them to `accepted`.
- **Next:** Configure the Python 3.12 `uv` project, `pyproject.toml`, and `Makefile` in Step 0.3.

### Step 0.3 — Python project · 2026-12-09 03:00 UTC · commit pending
- **Why:** Set up the `uv`-managed Python 3.12 package layout (`src/gdelt_intel/`), strict linting/typing gates (`ruff` + `mypy --strict`), pytest markers, and `Makefile` (§P0.3).
- **What I did:**
  - Created `.python-version` (`3.12`), `pyproject.toml` (only Phase 0 dependencies + dev tools), `README.md` stub (required by hatchling build metadata), `src/gdelt_intel/__init__.py`, `src/gdelt_intel/py.typed`, and `Makefile`.
  - Ran `uv sync` to resolve and lock dependencies into `uv.lock`.
  - Verified `scripts/privacy_check.py`, `ruff check`, `ruff format --check`, and `mypy --strict src`.
- **Inputs:** Python 3.12.4, `uv 0.13.1`, Phase 0 dependency list from `§P0.3`.
- **Outputs:** `.python-version`, `pyproject.toml`, `uv.lock`, `README.md`, `Makefile`, `src/gdelt_intel/__init__.py`, `src/gdelt_intel/py.typed`.
- **Results:** `ruff check`, `ruff format --check`, `mypy --strict src` (`1` source file), and `scripts/privacy_check.py` (`46` candidate files) all passed.
- **How much / how fast:** `51` resolved packages (`49` installed into `.venv`).
- **Difficulties:** `hatchling` build metadata required `README.md` to exist; added a minimal Phase 0 `README.md` stub (with zero untagged metrics) and re-ran `uv sync` cleanly.
- **Decisions:** Added `/Applications/Docker.app/Contents/Resources/bin` to `PATH` inside `Makefile` so `docker compose` works reliably across macOS shells.
- **Next:** Configure local PostgreSQL + pgvector and Redis containers, roles, and idle RAM measurement in Step 0.4.
