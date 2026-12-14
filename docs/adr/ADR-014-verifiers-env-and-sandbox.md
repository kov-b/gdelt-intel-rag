# ADR-014: Verifiers Environment Packaging, Sandbox Tooling, and Split Isolation

- **Status:** Accepted (`Phase B`, `2026-12-14`)
- **Context:** Phase B (`docs/PROJECT_SPEC_V2.md §B`) packages the GDELT event & policy evaluation suite into a self-contained RL environment (`env/gdelt_env/`) backed by `snap_train_v2` (train), `snap_v2` (dev/test), a contamination-resistant live split generator (`live-YYYYWW`), and a network-isolated DuckDB/Python sandbox tool (`run_sandbox`).
- **Observed Package Versions (`2026-12-14`):**
  - `duckdb == 2.0.1`
  - `pyarrow == 26.0.1`
  - `datasets == 5.2.0`
  - `huggingface-hub == 1.33.0`
  - `hypothesis == 6.173.3`
  - `pydantic == 2.14.4`
  - Optional RL extra: `verifiers>=0.1.0` (`[project.optional-dependencies] rl`). Because Prime Intellect's `verifiers` supports both `load_environment(**kwargs)` (v0 hub entrypoint) and `taskset / harness / rubric` (`SingleTurnEnv` / `MultiTurnEnv`, v1-compatible), `env/gdelt_env/` provides matching `SingleTurnHarness`, `MultiTurnToolHarness`, `Rubric`, HF `datasets.Dataset` loader, and `load_environment(**kwargs)` without forcing heavyweight PyTorch/TRL dependencies into the serving/CI virtualenv.

## Decisions

1. **Disjoint Snapshot Windows & Zero Gemini Training Data (`L1`):**
   - `train` tasks (`>= 5,000`) are derived deterministically from `snap_train_v2` (`2026-10-30..2026-11-12`, `520` public-domain/`CC-BY-4.0` docs only; `gemini_doc_count == 0`).
   - `dev` (`500`, `2026-11-14..2026-12-03` + `dev` tenant docs) and `test` (`1,000`, `2026-12-04..2026-12-13` + `test` tenant docs) come from `snap_v2`.
   - `live-YYYYWW` tasks come strictly from post-cutoff GDELT events (`>= 2026-12-14`), preventing temporal overlap with any training or static eval split.
   - Public exports remove all restricted `CNRY-*` tokens and `tenant_doc` canary records (`ENV_CARD.md`).

2. **Public-Only Hardened Container Sandbox (`B5`, `run_sandbox`):**
   - Exports ONLY the public `events` table (`public_events.parquet`) from PostgreSQL—never `documents`, `chunks`, `tenant_id`, or restricted canaries.
   - Executes untrusted SQL/Python inside Docker image `gdelt-intel-sandbox:v2.1` (`python:3.12-slim` + `duckdb` + `pyarrow`, non-root `uid=10001`) with `--network none --read-only --pids-limit 64 --memory 256m --cpus 1 --cap-drop ALL --security-opt no-new-privileges --tmpfs /tmp:rw,noexec,nosuid,size=64m`, mounting Parquet read-only (`/data/events.parquet:ro`), zero host environment variables, `timeout_sec <= 10`, and `8192`-byte stdout cap (`4096`-byte input cap).
   - Default `Settings.mcp_allowed_tools` remains `("hybrid_search", "query_event_metrics")` so existing `config/tools.lock.json` parity holds unchanged; `run_sandbox` is enabled explicitly via `MCP_ALLOWED_TOOLS` + scope `tools:run_sandbox` and logged in `audit_log`.
