# ADR-013: Selective Answering, Evidence Hydration, Multi-Hop Allocation, & Cache Ordering

- **Status:** Accepted (`Phase Z3`, `2026-12-14`)
- **Context:** Phase Z2 stabilized the lightweight `Xenova/ms-marco-MiniLM-L-12-v2` single-locus reranker and configuration parity (`ADR-012`), but the Z2 DEV baseline (`evals/datasets/golden_v1.0.0/dev.jsonl`, **offline v1 dataset, not a headline**, `n = 90`, `56` answerable, `reference_date = 2026-12-09`) exhibited a high `false_abstention_rate` of `0.464286` (despite `abstention_accuracy = 1.0` and `faithfulness_corrected = 0.966667`, yielding `answer_correctness = 0.232143`) `[src:evals/results/v2.0_z2_dev__2026-12-14T00-01-18Z.json#metrics]`. Four defects identified in [docs/AUDIT_v2.md](docs/AUDIT_v2.md) (`A3`, `A4`, `N4`, `N5`, `N8`) caused this bottleneck: (1) generator prompts received truncated `400`-character MCP snippets rather than full Postgres `chunks.text`, (2) multi-hop evidence competed in one top-`5` pool without per-hop representation, (3) v1's `ABSTAIN_RERANK_THRESHOLD=0.002` (calibrated for `bge-reranker-base`) and binary `>30%` citation drop over-abstained, and (4) `cache_lookup` executed *after* an LLM `parse_intent` call.

## Empirical DEV Calibration (`Z3.4`)

All threshold tuning and policy ablations were performed strictly on `evals/datasets/golden_v1.0.0/dev.jsonl` (`reference_date = 2026-12-09`, **offline v1 dataset, not a headline**; `test.jsonl` untouched):

| Run / Policy (`dev`, `n=90`) | Threshold `tau` | `coverage` | `false_abstention_rate` | `selective_accuracy` | `answer_correctness` | `faithfulness_corrected` | `abstention_accuracy` | Source |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `v2.0-z2` (Z2 baseline, snippets + `legacy_ratio`) | `0.002` | `0.535714` | `0.464286` | `—` | `0.232143` | `0.966667` | `1.0` | `[src:evals/results/v2.0_z2_dev__2026-12-14T00-01-18Z.json]` |
| `v2.0-z3-calib` (`keep_supported`, unconstrained) | `null` | `0.785714` | `0.214286` | `0.590909` | `0.464286` | `0.977273` | `1.0` | `[src:evals/results/v2.0_z3_calib_dev__2026-12-14T02-32-17Z.json]` |
| `z3_risk_coverage_dev` operating point (`AURC = 0.307602`) | `0.000254` | `0.785714` | `0.214286` | `0.590909` | `0.464286` | `—` | `1.0` | `[src:reports/evals/z3_risk_coverage_dev.json#chosen_point]` |
| `v2.0-z3-legacy-drop` (`legacy_ratio` at `tau*`) | `0.000254` | `0.785714` | `0.214286` | `0.659091` | `0.517857` | `0.931818` | `1.0` | `[src:evals/results/v2.0_z3_legacy_drop_dev__2026-12-14T02-36-47Z.json]` |

## Decisions

1. **Full-Text Evidence Hydration & Budget Packing (`Z3.1`, `N4`):**
   - `AgentDeps` (`src/gdelt_intel/agent/state.py`) stores truncated MCP passages in `snippet_cache` rather than polluting `text_cache`.
   - `_hydrate_missing_texts` (`src/gdelt_intel/agent/nodes.py`) fetches full `chunks.text` inside `tenant_tx` (preserving PostgreSQL RLS) before prompt assembly, and `generate_cited_answer_node` packs full chunks with `ContextBudgetPacker.pack(...)` (`src/gdelt_intel/retrieval/budget.py`).

2. **Multi-Hop Per-Hop Candidate Allocation & Explicit Hop Prompt (`Z3.2`, `A4`):**
   - When `intent["subqueries"]` has multiple hops, retrieval merges distinct hop chunks with `hop_id` metadata; `rerank_and_compact_node` applies `_select_multihop_pre_rerank` (`>= 6` candidates per hop) and `_select_multihop_post_rerank` (`>= 2` kept per hop).
   - `generate_cited_answer_node` selects `_SYSTEM_MULTIHOP_ANSWER` (`PROMPT_VERSION = "v2.0-z3.1"`) and renders explicit `hop="hop_k"` XML context tags; `evals/metrics.py` tracks `per_hop_recall_at_k` (`0.4` at `k=5` and `0.5667` at `k=10` on Z3 DEV calibration, **offline v1 dataset, not a headline**) `[src:evals/results/v2.0_z3_calib_dev__2026-12-14T02-32-17Z.json#by_category.multi_hop]`.

3. **Typed `AbstainReason`, `keep_supported` Adequacy, & DEV Risk-Coverage Threshold (`Z3.3`, `Z3.4`, `N5`):**
   - Every abstention carries a typed `AbstainReason` (`no_evidence`, `below_threshold`, `citation_drop`, `llm_declined`, `budget`, `tool_error`, `out_of_scope`) in state, `QueryResponse`, observability counters, and eval outputs (`coverage`, `selective_accuracy`, `abstention_by_reason`).
   - `verify_citations(..., drop_policy="keep_supported")` retains verified supported non-refusal sentences instead of rejecting the entire answer on `>30%` dropped sentences, while logging `citation_support_ratio` as a confidence feature and falling back to `citation_drop` only when zero non-refusal sentences remain cited. (Note on counterweight trade-off: on offline v1 DEV calibration at `tau* = 0.000254`, `keep_supported` achieved `faithfulness_corrected = 0.977273` at `coverage = 0.785714` (`v2.0_z3_calib_dev`), while `legacy_ratio` observed higher `answer_correctness = 0.517857` with lower `faithfulness_corrected = 0.931818` at `coverage = 0.785714` (`v2.0_z3_legacy_drop_dev`); `keep_supported` is retained as default to prioritize faithfulness without sacrificing coverage, and `citation_drop_policy` remains explicit under `config_hash` for Phase Z6 v2 tuning.) `[src:evals/results/v2.0_z3_calib_dev__2026-12-14T02-32-17Z.json#metrics]` `[src:evals/results/v2.0_z3_legacy_drop_dev__2026-12-14T02-36-47Z.json#metrics]`
   - Sweeping `top_rerank_prob` on `v2.0-z3-calib` (`evals/risk_coverage.py`) gives `AURC = 0.307602` and selects `ABSTAIN_RERANK_THRESHOLD = 0.000254` (maximizing `coverage = 0.785714` subject to `selective_accuracy >= 0.45` and `abstention_accuracy >= 0.90`, achieving `selective_accuracy = 0.590909`, `false_abstention_rate = 0.214286`, and `abstention_accuracy = 1.0`, offline v1 dataset, not a headline) `[src:reports/evals/z3_risk_coverage_dev.json#chosen_point]`. Raising `tau` back to v1's `0.002` drops DEV `coverage` to `0.767857` (`false_abstention_rate = 0.232143`, `selective_accuracy = 0.581395`) `[src:reports/evals/z3_risk_coverage_dev.json#points]`.

4. **Semantic Cache Before `parse_intent` (`Z3.5`, `A3`, `N8`):**
   - `build_agent_graph()` (`src/gdelt_intel/agent/graph.py`) wires `input_guard -> cache_lookup -> {refuse, finalize, parse_intent}` so cache lookup executes *before* any LLM call.
   - `cache_lookup_node` derives its `partition_key` via deterministic `_build_deterministic_cache_intent` (Clock-resolved `parse_query_filters` dates/countries plus `_extract_entities` / `_CACHE_ENTITY_DICT`), ensuring `finalize_node` stores under the exact same partition key.
   - Measured on local Postgres + Redis + Gemini (`reports/cache/z3_cache_hit_miss_latency.json`): cache-hit latency reaches `hit_p50_ms = 14.9` ms (`hit_p95_ms = 19.75` ms, `n = 20`, `hit_llm_calls = 0`) vs cache-miss latency `miss_p50_ms = 2503.51` ms (`miss_p95_ms = 2594.51` ms, `n = 5`, `168.02x` p50 speedup) `[src:reports/cache/z3_cache_hit_miss_latency.json]`.
