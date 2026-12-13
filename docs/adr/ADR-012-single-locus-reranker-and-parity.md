# ADR-012: Single-Locus Cross-Encoder Reranking & Eval-to-Prod Configuration Parity

- **Status:** Accepted (`Phase Z2`, `2026-12-13`)
- **Context:** The independent code audit ([docs/AUDIT_v2.md](docs/AUDIT_v2.md) `A9`, `N11`, `N1`–`N3`) identified three parity and latency defects: (1) production `create_app()` and `create_mcp_app()` omitted default reranker loading while evaluations always injected `CrossEncoderReranker`, (2) injecting a reranker caused double cross-encoder passes (once inside `execute_hybrid_search` and again in `rerank_and_compact_node`), and (3) `BAAI/bge-reranker-base` occupied `2154.47 MB` on disk and `1111.37 ms` p50 CPU latency, bloating the Docker image beyond Cloud Run cold-start goals `[src:reports/retrieval/z2_reranker_dev_sweep.json]`.

## Empirical DEV Reranker Sweep

Measured across all 56 `dev_answerable` queries in `evals/datasets/golden_v1.0.0/dev.jsonl` (`reference_date=2026-12-09`, `candidate_k=12`, `passage_char_cap=480` on `gdelt_rag_eval`, CPU ONNX) `[src:reports/retrieval/z2_reranker_dev_sweep.json]`:

| Candidate (`fastembed`) | Recall@5 | Hit@5 | MRR@10 | nDCG@10 | p50 CPU (ms) | p95 CPU (ms) | Cache Disk (MB) | Source |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `no_reranker_rrf_only` (20-cand baseline) | `0.4643` | `0.5357` | `0.4277` | `0.4464` | `—` | `—` | `0.00` | `[src:reports/retrieval/z2_reranker_dev_sweep.json]` |
| `Xenova/ms-marco-MiniLM-L-12-v2` (**selected**) | `0.4107` | `0.5000` | `0.2948` | `0.3321` | `261.06` | `299.33` | `256.39` | `[src:reports/retrieval/z2_reranker_dev_sweep.json]` |
| `Xenova/ms-marco-MiniLM-L-6-v2` | `0.3929` | `0.4643` | `0.3062` | `0.3381` | `128.63` | `151.03` | `174.92` | `[src:reports/retrieval/z2_reranker_dev_sweep.json]` |
| `jinaai/jina-reranker-v1-turbo-en` | `0.3839` | `0.4464` | `0.3474` | `0.3644` | `176.62` | `200.26` | `292.46` | `[src:reports/retrieval/z2_reranker_dev_sweep.json]` |
| `BAAI/bge-reranker-base` (prior v1 default) | `0.3661` | `0.4286` | `0.3188` | `0.3475` | `1111.37` | `1252.17` | `2154.47` | `[src:reports/retrieval/z2_reranker_dev_sweep.json]` |
| `jinaai/jina-reranker-v1-tiny-en` | `0.3482` | `0.4286` | `0.2901` | `0.3325` | `115.90` | `130.26` | `256.32` | `[src:reports/retrieval/z2_reranker_dev_sweep.json]` |

## Decisions

1. **Single Rerank Locus in Agent Harness (`AUD-N11`):**
   - `execute_hybrid_search` (`src/gdelt_intel/mcp_server/tools.py`) returns top-`k` / top-`20` RRF-fused candidates sorted by hybrid RRF score with **zero** cross-encoder pass in MCP.
   - `rerank_and_compact_node` (`src/gdelt_intel/agent/nodes.py`) is the sole cross-encoder reranking stage (`12` candidates capped at `480` characters -> top-`5` for `lookup`/`compare`; `20` round-robin date candidates -> top-`10` for `timeline`). This guarantees multi-hop / repeated searches are never double-reranked (`reranker.calls <= 1`).

2. **Lightweight Default Reranker Loaded in Production Lifespan (`AUD-A9`, `Z2.3`):**
   - Select `Xenova/ms-marco-MiniLM-L-12-v2` as default `RERANKER_MODEL`: among all tested rerankers it achieves the highest DEV Recall@5 (`0.4107`) and Hit@5 (`0.5000`), beating the prior `BAAI/bge-reranker-base` (`0.3661` Recall@5, `0.4286` Hit@5) by `+0.0446` Recall@5 while cutting CPU p50 latency from `1111.37 ms` to `261.06 ms` (`4.26x` faster) and reducing fastembed cache disk size from `2154.47 MB` to `256.39 MB` (`8.4x` smaller) `[src:reports/retrieval/z2_reranker_dev_sweep.json]`.
   - `create_app()` (`src/gdelt_intel/api/main.py`) loads `CrossEncoderReranker(model_name=cfg.reranker_model, cache_dir=cfg.fastembed_cache_dir)` during lifespan startup whenever `cfg.reranker_enabled` is true and no explicit test fake was injected.

3. **Counterweight & Future Tuning Note:**
   - Pure 20-candidate RRF (`no_reranker_rrf_only`) scored `0.4643` Recall@5 and `0.4277` MRR@10 on the small 56-item DEV split compared to `0.4107` Recall@5 for `ms-marco-MiniLM-L-12-v2` over 12 truncated candidates `[src:reports/retrieval/z2_reranker_dev_sweep.json]`. Keeping `RERANKER_ENABLED` (`bool`) and candidate count under `config_hash` allows Phase Z5/Z6 to test larger candidate pools (`20+`) and multi-hop fusion cleanly without changing architecture.

4. **Time Anchoring & `config_hash` Parity (`Z2.1`, `Z2.2`):**
   - All calendar date literals are removed from `src/` (`scripts/date_literal_lint.py` blocking at `0` violations). Runtime uses `Clock` (`SystemClock` in prod; `FixedClock` via fail-fast `EVAL_REFERENCE_DATE` / `--reference-date` in offline evals).
   - `compute_config_hash(settings)` hashes all behavior-affecting retrieval/model/harness knobs and system prompt SHA-256 digests (`build_prompt_hashes()`), exposed publicly via `GET /version`, persisted in eval reports, and verified by `scripts/parity_check.py`.
