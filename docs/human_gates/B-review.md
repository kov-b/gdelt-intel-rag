# HUMAN gate B-review — Verifiable RL Environment Sample Review & Cloud Sign-Off

- **Phase / step:** `B1` / `B-review` (`docs/PROJECT_SPEC_V2.md §B`, `AGENTS.md §8 H1`, `C1`)
- **Why a human must do this:** Under `AGENTS.md §8 H1`, an agent cannot certify its own benchmark/RL tasks with `"human:<id>"` labels or approve billable cloud workloads (`B7` Vertex/L4 leaderboard and `B8` external Hugging Face / Prime Intellect Hub publish).
- **What to inspect & approve:**
  1. Review the stratified sample of **`450`** `dev` tasks (`50` per family across all `9` families) staged in [`evals/_agent_drafts/b_review_sample.jsonl`](../../evals/_agent_drafts/b_review_sample.jsonl).
  2. Confirm:
     - `train` (`5,000` tasks from `snap_train_v2`, `2026-10-30`–`2026-11-12`) contains **`0`** Gemini-generated documents (`L1`).
     - `dev` (`500` tasks, `2026-11-14`–`2026-12-03`) and `test` (`1,000` tasks, `2026-12-04`–`2026-12-13`) share **`0`** gold documents with each other or with `train`.
     - Public sandbox Parquet ([`data/sandbox/public_events.parquet`](../../data/sandbox/public_events.parquet)) contains **`0`** tenant rows, columns, or canary markers.
     - All `7` degenerate policies score strictly below `honest_reference` in [`reports/rl/reward_pre_audit.json`](../../reports/rl/reward_pre_audit.json).
  3. Record human spot-check approval (`label_source: "human:<your-id>"` on audited rows or sign-off notes) and update `Status:` below to `done (<YYYY-MM-DD>, <your-id>)`.
  4. When ready to run billable **`B7`** (Vertex Gemini + L4 vLLM leaderboard) and external **`B8`** publish (`HF_TOKEN` / `PRIME_API_KEY`), also complete [`docs/human_gates/Z0-cloud.md`](Z0-cloud.md) and confirm [`docs/adr/ADR-010-tier-and-compute-choice.md`](../adr/ADR-010-tier-and-compute-choice.md).
- **Inputs (staged):**
  - `evals/_agent_drafts/b_review_sample.jsonl` (`450` pending draft tasks: `50` × `9` families)
  - `reports/env_v2/b1_taskset_manifest.json`
  - `reports/env_v2/b1_uniqueness_log.json`
  - `reports/rl/reward_pre_audit.json`
  - `reports/security/sandbox_escape_suite.json`
  - `reports/env_v2/live_split_latest.json`
- **Deferred (requires owner billing / Hub auth):**
  - `B7`: Vertex AI + Spot L4 vLLM leaderboard (`evals/results/b7_leaderboard_*.json`)
  - `B8`: Public HF dataset + Prime Intellect Environments Hub push (`strip_canaries_for_public_release` enforced)
- **Status:** waiting
