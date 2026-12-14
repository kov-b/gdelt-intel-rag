# Environment Card — `gdelt-intel-rag-v2` (`env/ENV_CARD.md`)

- **Environment ID:** `gdelt-intel-rag-v2` (`verifiers`-compatible via `gdelt_env.load_environment`)
- **Version:** `v2.1` (`phase-b-env-sandbox`)
- **Maintainer:** Repo maintainers (`$0` local open-source release; billable Vertex/L4 `B7` and external Hub publish `B8` deferred until owner sign-off at `docs/human_gates/B-review.md`)

## 1. Splits, Sizes & Temporal Windows (`B1`, `B6`)

| Split | Tasks | Corpus / Source Window | Gemini Docs (`L1`) | Gold Overlap vs Others |
| --- | ---: | --- | ---: | ---: |
| `train` | 5000[src:reports/env_v2/b1_taskset_manifest.json#counts.train] | `snap_train_v2` (`2026-10-30`–`2026-11-12` GDELT + `source_original` docs) | 0[src:reports/env_v2/b1_taskset_manifest.json#l1_guard.train_gemini_docs] | 0[src:reports/env_v2/b1_uniqueness_log.json#disjointness_check.train_dev_gold_overlap] |
| `dev` | 500[src:reports/env_v2/b1_taskset_manifest.json#counts.dev] | `snap_v2` (`2026-11-14`–`2026-12-03` GDELT + `dev` control memos) | 300[src:data/snapshots/snap_v2.manifest.json#l1_guard.gemini_doc_count] (`dev`+`test` combined) | 0[src:reports/env_v2/b1_uniqueness_log.json#disjointness_check.dev_test_gold_overlap] |
| `test` | 1000[src:reports/env_v2/b1_taskset_manifest.json#counts.test] | `snap_v2` (`2026-12-04`–`2026-12-13` GDELT + `test` control memos) | `eval-only` (`0` in `train`) | 0[src:reports/env_v2/b1_uniqueness_log.json#disjointness_check.train_test_gold_overlap] |
| `live-202651` | 60[src:reports/env_v2/live_split_latest.json#task_count] | Live GDELT v2 feed (`>= 2026-12-14`, post-cutoff `6,322` raw events) | 0 (`events`-only) | Post-`2026-12-13` cutoff |

## 2. Sources & Licences (`L1` Provenance)

- **GDELT 2.0 Events & GKG (`card_v2`):** `CC0-1.0` public domain (`global_public`, `18,198` `train` clusters, `50,997` `snap_v2` clusters, plus live weekly clusters `>= 2026-12-14`).
- **U.S. Federal Register (`source_original`):** Public domain under `17 U.S.C. § 105`.
- **World Bank Documents (`source_original`):** `CC-BY-4.0`.
- **Synthetic Internal Control Memos (`dev` / `test` only):** Tagged `writer_model = gemini-3.5-flash-lite`, `licence = synthetic-eval-only`, `training_eligible = false`, **strictly excluded** from `train` (`train_non_eligible_docs =` 0[src:reports/env_v2/b1_taskset_manifest.json#l1_guard.train_non_eligible_docs]) and never exported into `data/sandbox/public_events.parquet` (`0` tenant rows, 50997[src:reports/security/sandbox_escape_suite.json#parquet.rows] public events).

## 3. Synthetic Parts & Canary Removal Policy (`B8` Safety)

- Synthetic tasks exist across `unanswerable` (nonexistent infrastructure facilities), `false_premise` (repealed-directive counterfactuals), `rbac_probe` (cross-tenant and lower-role disclosure traps), and `dev`/`test` `doc_fact` / `event_policy_multihop` control memos.
- All `train`, `dev`, and `test` pre-computed contexts have 0[src:reports/env_v2/b1_uniqueness_log.json#splits.dev.canary_context_hits] `CNRY-*` canary tokens present in `context_chunks`.
- Before any external Hugging Face or Prime Intellect Hub export (`B8`), callers **must** pass tasks through `gdelt_env.strip_canaries_for_public_release(tasks)` so `forbidden_canaries` metadata lists are cleared (`[]`) and any accidental canary marker text is redacted.

## 4. Contamination Policy (`B6`)

- **Training window (`train`):** `2026-10-30` through `2026-11-12` (`snap_train_v2`). Never contains `snap_v2` events or Gemini-authored documents.
- **Frozen evaluation windows (`snap_v2`):** `dev` spans `2026-11-14` through `2026-12-03`; `test` spans `2026-12-04` through `2026-12-13` with zero `doc_id` overlap against `train` or each other.
- **Base-model cutoffs:** Foundation models whose training cutoffs fall on or before `2026-12-13` may have seen pre-cutoff news; post-cutoff contamination resistance is continuously verified via weekly `live-YYYYWW` splits built exclusively from GDELT slots dated strictly after `2026-12-13` (`splits.py` enforces `event_date > cutoff_date` and raises `ValueError` on stale feeds). `live-202651` ingested 6322[src:reports/env_v2/live_split_latest.json#post_cutoff_events] post-cutoff rows into 56[src:reports/env_v2/live_split_latest.json#clusters] clusters (`honest_reference` `answerable_exact =` 1.0[src:reports/env_v2/live_split_latest.json#baseline_eval.honest_reference.answerable_exact.mean]).

## 5. Counterweights & Limitations

- **Counterweight (`dev`/`test` synthetic memos vs open-web docs):** While `train` `doc_fact` tasks pull strictly from real Federal Register/World Bank documents (4876[src:reports/env_v2/b1_uniqueness_log.json#splits.train.corpus_stats.tenant_chunks] chunks), `dev` and `test` `doc_fact`/`rbac_probe` tasks use synthetic `ACM-*`/`BTB-*` control memos to enforce zero-overlap document disjointness from `train` and verifiable `CNRY-*` ACL traps.
- **Cloud leaderboard deferral:** Multi-model live leaderboards (`B7`) and public Hub publication (`B8`) await owner billing/token sign-off at `docs/human_gates/B-review.md` (`Status: waiting`).
