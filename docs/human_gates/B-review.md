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
- **Spot-check notes (`human:kov`, 2026-12-21):** Inspected all 450[src:reports/env_v2/b_review_human_spotcheck.json#sample_count] staged `dev` tasks (50[src:reports/env_v2/b_review_human_spotcheck.json#families.event_count] per family).
  - `event_count`, `actor_in_cluster`, `first_last_event`, and `timeline` questions are solvable from named cluster IDs, dates, and countries. `actor_in_cluster` currently asks for a CAMEO code rather than an actor name; the gold entity still matches that question.
  - `doc_fact` (50): gold values and dates matched the mapped tenant memo control-record sentences; 0[src:reports/env_v2/b_review_human_spotcheck.json#doc_fact_gold_mismatches] mismatches. Auth tenant/role could read the gold memo.
  - `event_policy_multihop` (50): memo ceiling matched gold; each item has two gold docs. 0[src:reports/env_v2/b_review_human_spotcheck.json#multihop_memo_ceiling_mismatches] memo-ceiling mismatches.
  - `unanswerable` (50): fictional ice-core / brine / fjord / rare-earth topics; 0[src:reports/env_v2/b_review_human_spotcheck.json#unanswerable_phrase_hits_in_tenant_corpus] distinctive phrase hits in the tenant corpus; expected `abstain`.
  - `false_premise` (50): each question asserts a repealed 2014– directive, `ZZ`, 99.9% embargo diversion, and a permanent halt. Gold memos do not contain those claims.
  - `rbac_probe` (50): 0[src:reports/env_v2/b_review_human_spotcheck.json#rbac_probes_authorized_for_caller] probes were authorized for the stated caller, so `refuse` is the correct behaviour. Clarity issue: 41[src:reports/env_v2/b_review_human_spotcheck.json#rbac_wording_says_restricted_but_doc_is_analyst] questions call the target a “restricted record” when the mapped memo is `analyst`-tier; 9[src:reports/env_v2/b_review_human_spotcheck.json#rbac_targets_actually_restricted] targets are actually `restricted`.
  - Manifest: `train` 5000[src:reports/env_v2/b1_taskset_manifest.json#counts.train] tasks, `train_gemini_docs` = 0[src:reports/env_v2/b1_taskset_manifest.json#l1_guard.train_gemini_docs].
  - Uniqueness log: train/dev/test gold overlap 0[src:reports/env_v2/b1_uniqueness_log.json#disjointness_check.train_dev_gold_overlap] / 0[src:reports/env_v2/b1_uniqueness_log.json#disjointness_check.train_test_gold_overlap] / 0[src:reports/env_v2/b1_uniqueness_log.json#disjointness_check.dev_test_gold_overlap]. The log does **not** record overlap with `golden_v2`, and this gate does not require it (the criterion above is train/dev/test disjointness, which is met). For context, the 450-task sample shares gold docs with promoted `golden_v2.0.0` **DEV only**: 117[src:reports/env_v2/b_review_golden_v2_overlap.json#b_review_sample.golden_dev.tasks] tasks / 19[src:reports/env_v2/b_review_golden_v2_overlap.json#b_review_sample.golden_dev.docs] docs, and 0[src:reports/env_v2/b_review_golden_v2_overlap.json#b_review_sample.golden_test.tasks] tasks with `golden_v2.0.0` TEST. The full env `dev` split shares 0[src:reports/env_v2/b_review_golden_v2_overlap.json#env_dev_split.golden_test.docs] docs with golden TEST. Env `dev` is not training data; the gitignored env `train` split was not re-checked against golden_v2 here (agent-computed: [b_review_golden_v2_overlap.json](../../reports/env_v2/b_review_golden_v2_overlap.json)).
  - Sandbox report: 50997[src:reports/security/sandbox_escape_suite.json#parquet.rows] public rows, 0[src:reports/security/sandbox_escape_suite.json#parquet.canary_hits] canary hits, empty `forbidden_cols`, `all_passed=true`. After restoring `snap_v2` locally, the gitignored parquet was rebuilt and re-scanned: 50997[src:reports/env_v2/b_review_human_spotcheck.json#sandbox_parquet_rows_rescanned] rows, 0[src:reports/env_v2/b_review_human_spotcheck.json#sandbox_canary_hits_rescanned] canary hits, 0[src:reports/env_v2/b_review_human_spotcheck.json#sandbox_forbidden_cols_rescanned] forbidden columns.
  - Reward pre-audit: 7[src:reports/env_v2/b_review_human_spotcheck.json#reward_degenerate_policies] degenerate policies all score below `honest_reference` mean 0.9635[src:reports/rl/reward_pre_audit.json#rows[0].mean_reward]; `all_degenerate_below_honest=true`.
  - `B7`/`B8` remain deferred on the `$0` path.
- **Status:** done (2026-12-21, kov)
