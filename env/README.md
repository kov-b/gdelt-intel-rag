# `gdelt_env` — Verifiable RL & Multi-Turn Environment (`v2.1`)

`env/` packages the Prime Intellect `verifiers`-compatible intelligence-RAG environment (`gdelt-intel-rag-v2`) with deterministic typed verifiers, multi-objective reward-hacking protections, single-turn and bounded multi-turn tool harnesses, a hardened Docker + DuckDB public Parquet sandbox, and contamination-resistant live weekly splits.

## Package Layout

- `env/gdelt_env/schemas.py`: `EnvTask`, `TypedGold`, `ContextChunk`, `ParsedResponse`, `VerificationReport`, `RubricWeights`, `RewardBreakdown`.
- `env/gdelt_env/tasks.py`: Deterministic taskset generator (`train`, `dev`, `test`) over PostgreSQL snapshots `snap_train_v2` (`L1`, zero Gemini memos) and `snap_v2`, enforcing strict document and time-window disjointness plus ACL-predicated hybrid RRF context pre-computation.
- `env/gdelt_env/verifiers.py`: Pure deterministic verifiers for typed exact answers (digits + number words, ISO dates, entities, cluster-ID lists), citation validity, span support, multi-hop distinct-doc checks, Kendall's tau timeline ordering, context-copy detection, and fail-closed ACL/canary verification.
- `env/gdelt_env/rewards.py`: Multi-objective `Rubric` gating answer rewards behind grounded citation validity and span support.
- `env/gdelt_env/audit_rewards.py`: Evaluates `honest_reference` against `7` degenerate reward-hacking policies and emits `reports/rl/reward_pre_audit.json` + `docs/rl/reward_design.md`.
- `env/gdelt_env/harness.py`: `SingleTurnHarness`, `MultiTurnToolHarness` (`hybrid_search`, `query_event_metrics`, `run_sandbox`; `max_turns=4`, `max_tool_bytes=4096`), bootstrap 95% CIs, and `load_environment(...)`.
- `env/gdelt_env/sandbox_tool.py` & `env/sandbox/`: Public-only `events` Parquet exporter (`data/sandbox/public_events.parquet`) and hardened container runner (`--network none --read-only --pids-limit 64 --memory 256m --cpus 1.0 --cap-drop ALL`).
- `env/gdelt_env/splits.py`: Weekly post-cutoff GDELT 2.0 split generator (`live-YYYYWW >= 2026-12-14`).

## Quickstart (`$0` Local Mode)

```bash
# 1. Load environment bundle (verifiers-compatible Dataset + Rubric + Harness)
PYTHONPATH=.:src:env .venv/bin/python -c "
from gdelt_env import load_environment
env = load_environment(split='dev', mode='single_turn')
print(env['env_id'], len(env['tasks']), env['dataset'].column_names)
"

# 2. Rebuild 5K / 500 / 1K tasksets + B-review sample (requires local Postgres snapshots)
PYTHONPATH=.:src:env .venv/bin/python -m gdelt_env.tasks

# 3. Run 7-policy RL reward pre-audit on DEV
PYTHONPATH=.:src:env .venv/bin/python -m gdelt_env.audit_rewards

# 4. Run live post-cutoff weekly split
PYTHONPATH=.:src:env .venv/bin/python -m gdelt_env.splits
```

For dataset licensing, canary redaction, and contamination cutoffs see [`ENV_CARD.md`](ENV_CARD.md) and [`ADR-014`](../docs/adr/ADR-014-verifiers-env-and-sandbox.md).
