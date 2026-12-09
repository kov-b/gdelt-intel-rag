# Phase 3 Worklog — Retrieval Quality: Hybrid FTS, Reranking & DEV Ablations (`v0.2a` → `v0.2c`)

Branch: `phase-3-retrieval-quality`

### Step 3.0 — Branch setup, package version bump & `matplotlib` dev dependency · 2026-12-09 21:43 UTC · commit `06aa9bf`
- **Why:** Prepare `phase-3-retrieval-quality` from `main@dbf2efd` (`phase-2-done`), bump package version to `0.2.0`, add `matplotlib` for the Phase 3 HNSW recall-vs-latency plot (`§P3.4` Arm G), and establish Phase 3 tracking (`§P3.0`).
- **What I did:**
  - Branched `phase-3-retrieval-quality` from `main` (`dbf2efd` / `phase-2-done`).
  - Added `matplotlib==3.11.2` as a dev dependency via `uv add --dev matplotlib`, updated `pyproject.toml` version to `0.2.0`, and refreshed `uv.lock`.
  - Initialized `docs/worklog/phase-03.md`.
- **Inputs:** `main@dbf2efd`, frozen `snap_20261209`, Phase 2 baseline `v0.1` (`evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json`) & DEV taxonomy (`evals/error_analysis/v0.1/taxonomy.md`).
- **Outputs:** Updated `pyproject.toml`, `uv.lock`, `docs/worklog/phase-03.md`.
- **Results:** `matplotlib==3.11.2` installed in dev virtualenv; `ruff` and `privacy_check` clean.
- **How much / how fast:** Dependency installation completed in `11 s`.
- **Difficulties:** none.
- **Decisions:** Keep `v0.2a`, `v0.2b`, and `v0.2c` tuning strictly on `golden_v1.0.0` DEV (`90` items), executing TEST (`210` items) once per milestone version against immutable `v0.1`.
- **Next:** Implement `src/gdelt_intel/retrieval/query_parser.py`, `src/gdelt_intel/retrieval/sparse.py`, and filter-aware `dense_retrieve` (Step 3.1).


### Step 3.1–3.2 — Deterministic `query_parser`, ACL FTS, RRF fusion & `v0.2a` evaluation · 2026-12-09 21:52 UTC · commit pending
- **Why:** Overcome the single-shot dense `Recall@5` ceiling (`92%` of `v0.1` errors) with ACL-filtered PostgreSQL FTS (`ts_rank_cd`), deterministic country/date SQL filters, and Reciprocal Rank Fusion (`k=60`) (`§P3.1`, `§P3.2`, `A3.1`, `A3.2`).
- **What I did:**
  - Implemented `src/gdelt_intel/retrieval/query_parser.py` reusing `load_reference_tables()` (`36` unit tests in `tests/unit/test_query_parser.py`, covering `"Georgia"`, `"Congo"`, `"Korea"` ambiguities and date windows).
  - Updated `src/gdelt_intel/retrieval/dense.py` with SQL date/ISO2/source filters inside `tenant_tx` and implemented `src/gdelt_intel/retrieval/sparse.py` (`fts_retrieve` using strict + salient-OR `websearch_to_tsquery('english', ...)` and `ts_rank_cd(..., 32)`).
  - Implemented pure `rrf_fuse` and `hybrid_retrieve` in `src/gdelt_intel/retrieval/hybrid.py`, `CrossEncoderReranker` (`reranker.py`), `ContextBudgetPacker` (`budget.py`), and `HybridRAGPipeline` (`src/gdelt_intel/pipelines/hybrid_rag.py`), plus `2` RRF property tests (`test_hybrid_rrf.py`), `2` reranker/budget unit tests (`test_reranker_and_budget.py`), and `test_hybrid_acl.py`.
  - Extended `evals/run_eval.py` for `v0.2a`/`v0.2b` and paired bootstrap/McNemar comparisons, then ran `v0.2a` on DEV and once on TEST.
- **Inputs:** Frozen `snap_20261209`, `golden_v1.0.0`, `faithfulness_v2` judge validation, `v0.1` baseline JSONLs.
- **Outputs:** `src/gdelt_intel/retrieval/{query_parser,sparse,hybrid,reranker,budget}.py`, `src/gdelt_intel/pipelines/hybrid_rag.py`, unit/integration tests, `evals/results/v0.2a_hybrid_rrf_{dev__2026-12-09T21-48-08Z,__2026-12-09T21-51-27Z}.json`.
- **Results:**
  - `131` unit tests + `test_hybrid_acl.py` passed (`0` unauthorized leaks in FTS or hybrid); `ruff` and `mypy --strict` (`55` files) clean.
  - `v0.2a` DEV (90[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#dataset.n] items): Recall@5 jumped +0.1161[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#paired_vs.recall_at_5_delta] (`95% CI`: [0.0179[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#paired_vs.recall_at_5_ci95[0]], 0.2143[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#paired_vs.recall_at_5_ci95[1]]]) to 0.4643[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#metrics.recall_at_5] (Recall@20 0.6696[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#metrics.recall_at_20], MRR@10 0.4132[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#metrics.mrr_at_10], 0[src:evals/results/v0.2a_hybrid_rrf_dev__2026-12-09T21-48-08Z.json#metrics.rbac_leak_count] RBAC leaks).
  - `v0.2a` TEST (210[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#dataset.n] items): Recall@5 0.4462[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.recall_at_5] (Recall@20 0.6577[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.recall_at_20]), Hit@5 0.5385[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.hit_at_5] (McNemar p 0.0872[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#paired_vs.hit_at_5_mcnemar_p], 19 FAIL->PASS vs 9 PASS->FAIL), MRR@10 +0.0746[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#paired_vs.mrr_at_10_delta] (`95% CI`: [0.0197[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#paired_vs.mrr_at_10_ci95[0]], 0.1312[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#paired_vs.mrr_at_10_ci95[1]]]), Abstention 100.00%[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.abstention_accuracy], 0[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.rbac_leak_count] RBAC leaks.
- **How much / how fast:** `v0.2a` TEST ran in `3m 01s` (`p50` 717.50 ms[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.latency_ms.p50]; FTS p50 11.37 ms[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.latency_ms.by_stage.fts.p50], RRF p50 0.22 ms[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.latency_ms.by_stage.rrf.p50]); normalized cost $0.56[src:evals/results/v0.2a_hybrid_rrf__2026-12-09T21-51-27Z.json#metrics.cost_usd_per_1k_queries] / 1K queries (`$0.1718` TEST spend).
- **Difficulties:** Avoided `ruff` `S608` SQL warnings without `# noqa` by using parameterized `NULL`-guarded SQL clauses with two static table/column templates (`embedding`/`embedding_ctx` and `tsv`/`tsv_ctx`).
- **Decisions:** TEST shows `+21.15 pp` unused recall inside `Recall@20` (`0.6577`) vs `Recall@5` (`0.4462`), confirming cross-encoder reranking over top-20 (`v0.2b`) as the direct next gain.
- **Next:** Measure tokenizer budget error on `50` DEV samples and evaluate `v0.2b` (`BAAI/bge-reranker-base` + `ContextBudgetPacker`) on DEV and once on TEST (Step 3.3).
