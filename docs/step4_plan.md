# Step 4 Evaluation Plan — Sealed `golden_v2.1.0` Multi-Model & `v2.5` vs `v2.6` Benchmark

> **Pre-registration notice:** This plan is written and committed **before opening or running any system on `evals/datasets/golden_v2.1.0/`**. No code, prompts, retrieval rules, or thresholds may be tuned on `golden_v2.1.0` before or after execution.

---

## 1. Frozen Code Commits & Immutability

| Role | Git Commit | Scope |
| --- | --- | --- |
| **Frozen `v2.6` code commit** | **`4032860`** (`4032860288ca4506710342023cce7ace02acc3fb`) | Final `v2.6` harness plus Step 4 pre-flight fixes (OpenAI `gpt-6.2-sol`/`gpt-6.1-terra` reasoning client, strict JSON schema normalizer, and `_resolve_chat_completions_url`; Anthropic thinking client omitting `temperature` with `output_config.effort` + `output_config.format` `json_schema` + `schema_enforcement_failed` + `usage.output_tokens_details.thinking_tokens`; isolated `vertex/gemini-3.1-flash-lite` judge startup guard with transport/timeout retries; crash-safe Pass 1 & Pass 2 JSONL checkpointing under gitignored `.cache/eval_checkpoints/` with `--resume`; Pass 1 `--max-cost-usd` enforcement saving partial results; `correctness_v3` ISO country codes + extra non-contradicting details rule; snapshot manifest DB verification before first model call saving `corpus.database_name`; `abstain_reason`-only `is_failure_abstention`; explicit timeout env/CLI flags saved in `report.config["timeouts"]`; real per-query token accounting; pre-registered `scripts/compare_step4_runs.py` and `scripts/score_v25_with_v26_rules.py` preserving `v2.5` `config_summary` and reporting `v2.5` `matched_retrieval` as `"not available"`). Zero edits to `src/`, `evals/`, or `config/tools.lock.json` are allowed after `4032860`. |
| **`v2.5` baseline commit** | **`c469acb`** (last `main` commit before PR #16) | Executed from a clean detached `git worktree` at `c469acb` against the same `snap_v21` database (`gdelt_rag_v21`), with matching timeout/judge env vars (Section 3), then scored under the identical `4032860` rules (`RETRIEVAL_SCORED_CATEGORIES` excl. `metrics`, `deterministic_timeline_v1` in code for timelines, `correctness_v3` on `vertex/gemini-3.1-flash-lite`, and `is_failure_abstention`) via `scripts/score_v25_with_v26_rules.py`. |

- **Non-logic pricing catalog note:** `git diff 4032860 -- src/ evals/ config/tools.lock.json` must remain empty throughout Step 4.
- **Database pre-flight verification (`--check-db-only`):** Before loading models or making any LLM call, `evals/run_v03_eval.py` checks `current_database()`, `COUNT(*) FROM documents`, and `MAX(event_date) FROM events` against `data/snapshots/<snapshot_id>.manifest.json` and exits with `RuntimeError` on any mismatch, recording `corpus.database_name` in every report. Verified on `gdelt_rag_v21` (`0` questions, `0` model calls): `snapshot_id=snap_v21`, `database_name=gdelt_rag_v21`, `documents=3360`, `chunks=8328`, `latest_event_date=2026-12-24`. Negative check against `gdelt_rag_v2` exited `1` with all three mismatches.

---

## 2. Dataset Provenance, Limitations & Leakage Disclosure (`golden_v2.1.0`)

- **Dataset:** `evals/datasets/golden_v2.1.0/test.jsonl` (`n = 175` items, post-cutoff snapshot `snap_v21`, event window `2026-12-15` to `2026-12-24`, `reference_date = 2026-12-24`, `0` gold document overlap with `golden_v2.0.0`).
- **Templated questions & non-human labels (`human_evidence: false`):** `golden_v2.1.0` uses **templated questions** (exact-ID lookup for `ACM-####` / `BTB-####` / `cls_<hex>`, SQL metrics aggregates, and structured country / CAMEO root code / date timeline queries) labelled with **AI-assisted labels (`label_source: "ai:kov"`, `human_evidence: false`)**. Results measure generalization to fresh post-cutoff events and documents under those templates — **not** open-ended organic user queries and **not** independent human-gold evaluation.
- **Repeated access-control questions (`11` items):** **11 of the access-control (`cross_tenant_rbac` / `cross_role_rbac`) questions in `golden_v2.1.0` repeat `golden_v2.0.0` questions.** Security pass rates on those 11 items are therefore **not** unseen generalization. Every Step 4 table will report:
  1. Full sealed set (`n = 175`), and
  2. **Novel-only slice (`n = 164`)** excluding the 11 repeated access-control questions (plus novel-only RBAC leak count separately).

---

## 3. Exact Systems & Models (6 Active Runs, 1 Pass Each; Qwen Dropped)

All 6 active runs share the same `snap_v21` PostgreSQL database (`gdelt_rag_v21`), `EVAL_LLM_CACHE=false`, `reference_date=2026-12-24`, unified timeouts (`llm_timeout_sec = 120 s`, `harness_run_timeout_sec = 180 s`, `db_statement_timeout_ms = 15000`, `mcp_tool_timeout_sec = 20.0`, eval HTTP client `210 s`), explicit `llm_reasoning_effort = "low"` for reasoning/thinking models (with `temperature` omitted where required by the provider API, and raised output caps `2048` / `4096` / `8192` so thinking tokens never truncate JSON), and the same isolated scoring stack (`deterministic_timeline_v1` in code for all `timeline` rows; `correctness_v3` with ISO country codes `CA`=Canada, `IN`=India, `DE`=Germany plus the extra non-contradicting details rule; judge strictly enforced as `vertex/gemini-3.1-flash-lite` regardless of generator provider).

- **`v2.5` (`c469acb`) environment variables, fixed metrics timeout & judge confirmation:** Pass 1 at `c469acb` runs with all four timeout env vars explicitly set: `DB_STATEMENT_TIMEOUT_MS=15000`, `MCP_TOOL_TIMEOUT_SEC=20.0`, `LLM_TIMEOUT_SEC=120`, and `HARNESS_RUN_TIMEOUT_SEC=180`. **Fixed `3`-second metrics limit:** `c469acb` has a hard-coded `SET LOCAL statement_timeout = 3000` on `query_event_metrics` queries in `src/gdelt_intel/mcp_server/tools.py` line `364` that env vars cannot change. Step 4 will explicitly report any `v2.5` `metrics` row that times out, and `scripts/compare_step4_runs.py` reports `v2.5` vs `v2.6` **both with and without** those timed-out rows. After Pass 1, `v2.5` answers are scored under frozen `v2.6` `correctness_v3` + `deterministic_timeline_v1` + `is_failure_abstention` on `vertex/gemini-3.1-flash-lite`.

| # | System Tag | Harness Commit | Provider | Exact Model ID | Funding Source | Per-Run Cap (`--max-cost-usd`, Judge Incl.) |
| --- | --- | --- | --- | --- | --- | ---: |
| 1 | `v2.5_gemini` | `c469acb` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) | `$0.60` |
| 2 | `v2.6_gemini` | `4032860` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) | `$0.60` |
| 3 | `v2.6_claude_haiku` | `4032860` | `anthropic` | `claude-haiku-5-5` | Cash (Anthropic API) | `$0.50` |
| 4 | `v2.6_claude_sonnet` | `4032860` | `anthropic` | `claude-sonnet-5-6` | Cash (Anthropic API) | `$4.25` |
| 5 | `v2.6_gpt61_terra` | `4032860` | `openai` | `gpt-6.1-terra` *(replaces retired `gpt-5-mini`)* | Cash (OpenAI API) | `$1.50` |
| 6 | `v2.6_gpt62_sol` | `4032860` | `openai` | `gpt-6.2-sol` *(replaces retired `gpt-5`)* | Cash (OpenAI API) | `$2.50` |
| ~~7~~ | ~~`v2.6_qwen3_8b_fp8`~~ | ~~`d5b2b35`~~ | ~~`self_hosted` (Cloud Run L4)~~ | ~~`Qwen/Qwen3-8B-FP8`~~ | **DROPPED** | HF `429` rate limit (no `HF_TOKEN`), Cloud Build disabled, `4m` startup probe timeout (torn down: `0` GCP resources left) |

- **Judge caveat:** `gemini-3.1-flash-lite` scores non-timeline `correctness_v3` and `faithfulness_v3` across all 6 active runs. Because Gemini judges Gemini alongside Claude and GPT, self-family judge bias is a known caveat for LLM-judged non-timeline rows; deterministic metrics (`timeline` correctness, `recall@5`, `hit@5`, `abstention_accuracy`, `citation_validity`, and `rbac_leak_count`) have zero judge bias. `faithfulness_observed` will be reported as raw/unadjusted (`faithfulness_corrected: null`) until independent human `Z6-eval` labels exist.

---

## 4. Main Metric & Secondary Metrics

- **Main metric (primary endpoint):** **`answer_correctness`** across all answerable items (`category in ANSWERABLE_CATEGORIES`), where:
  - `timeline` rows are scored **in code** via `deterministic_timeline_v1` (exact cluster-ID set match, non-decreasing dates, any intra-day permutation allowed, exact entry date match when listed).
  - Non-timeline answerable rows are scored via `correctness_v3` (`gemini-3.1-flash-lite`, clarifying ISO country codes `CA` = Canada, `IN` = India, `DE` = Germany, and that extra details not in Expected Claims are not a reason to mark false unless they contradict an Expected Claim).
  - False abstentions and failed/errored calls count as **`0.0` (incorrect)** in the denominator.
- **No `v2.5` vs `v2.6` comparison on `faithfulness` or `citation_validity`:** Do **not** compare `faithfulness_observed` or `citation_validity` between `v2.5` (`c469acb`) and `v2.6`. `c469acb` passes only the top `5` passages to the judge and uses the older `faithfulness_v2` judge prompt, whereas `v2.6` passes all retrieved chunks under `faithfulness_v3`. Those two metrics are only comparable across the `v2.6` systems (Systems #2–#7).
- **Secondary metrics:**
  - Retrieval (strictly excluding `metrics` via `RETRIEVAL_SCORED_CATEGORIES`): `recall@5`, `hit@5`, `mrr@10`, `ndcg@10` (`recall@20: null`, never copied from `recall@5`).
  - Calibration & grounding: `false_abstention_rate`, `coverage`, `selective_accuracy`, `abstention_accuracy` *(failure abstentions score `0.0`, tracked in `failed_abstention_queries`)*, `citation_validity` *(within `v2.6` only)*, `faithfulness_observed` *(raw unadjusted, within `v2.6` only)*.
  - Security: `rbac_leak_count`, `rbac_failed_queries`, `rbac_passed_queries`, `rbac_pass_rate`, and `95%` zero-event upper bound (reported for full RBAC slice AND novel-only slice excluding the 11 repeated questions).
  - Systems: `latency_ms` (`p50`, `p95`), real `input_tokens`, `output_tokens`, `thinking_tokens`, `cached_input_tokens` (measured, never assumed or 85/15-estimated), `tool_error_queries`, `timeout_error_queries`, `provider_error_queries`, `schema_error_queries`, `intent_fallback_queries`, `cutoff_queries`, `refusal_queries`, total USD cost, and `cost_usd_per_1k_queries`.

---

## 5. Paired Statistical Tests

- **Primary pre-registered comparison (Experiment 4A — Harness Upgrade):**
  - `v2.6_gemini` (`4032860`) vs `v2.5_gemini` (`c469acb`) on matched `qid`s.
  - Tests: paired bootstrap `95%` CI (`B = 10,000`, seed `42`) + exact two-sided McNemar test on `answer_correctness` (main metric) and on `recall@5` / `hit@5` (excl. `metrics`).
  - **Decision rule:** Claim an improvement **only** if the paired `95%` CI strictly excludes `0` (`lo > 0` for higher-is-better; `hi < 0` for `false_abstention_rate`).
- **Secondary exploratory comparisons (Experiment 4B — Cross-Model on Frozen `v2.6`):**
  - Each of the 4 other `v2.6` models (`claude-haiku-5-5`, `claude-sonnet-5-6`, `gpt-6.1-terra`, `gpt-6.2-sol`) paired against `v2.6_gemini`, plus frontier-vs-budget pairs (`claude-sonnet-5-6` vs `claude-haiku-5-5`; `gpt-6.2-sol` vs `gpt-6.1-terra`).
  - Report paired bootstrap `95%` CIs + exact two-sided McNemar `p`-values with **Holm-Bonferroni** family-wise error adjustment (`alpha = 0.05`) across the 4 comparisons against `v2.6_gemini`.
  - Executed by pre-registered script `scripts/compare_step4_runs.py` (tested on the 6 smoke reports in `reports/evals/step4_comparison_smoke_check.json`).

---

## 6. One Run Per System & Failed-Call Handling

- **Strictly one run per system:** Each of the 7 systems executes **once** end-to-end with `EVAL_LLM_CACHE=false` and `temperature=0.0`. No cherry-picking, no prompt edits, and no selective re-execution of failing questions. All 7 full JSON reports and redacted per-query JSONL logs (`retrieved_source_ids`, `cited_source_ids`, error reasons) will be committed unchanged.
- **Transient error retries:** Existing client retry logic handles transient transport/HTTP errors (`408`, `429`, `500`, `502`, `503`, `504`, `529`, timeouts) up to `max_retries=4` (`llm_timeout_sec = 120 s`, `harness_run_timeout_sec = 180 s`, eval HTTP client `210 s`) with jittered exponential backoff and fail-fast on hard quota/spend-cap `429` responses.
- **Failed calls after retries / schema parse failures:**
  - Never dropped from the denominator and never manually re-run per item.
  - Inside the agent, an unrecovered failure fails closed to `abstained=true` (`abstain_reason="tool_server_unavailable"`, `"provider_unavailable"`, `"schema_error"`, `"max_tokens_cutoff"`, `"run_timeout"`, or `"generation_error"`). `is_failure_abstention` checks **strictly `abstain_reason`**: only those terminal failure abstentions score `0.0` on `abstention_accuracy` and count as `rbac_failed_queries` (never RBAC passes). If `parse_intent` or `reformulate` fell back to rules earlier and the answer step then declined cleanly, it counts as a valid abstention and RBAC pass while still incrementing `intent_fallback_queries`.
  - Every run explicitly reports `tool_error_queries`, `timeout_error_queries`, `provider_error_queries`, `schema_error_queries`, `failed_abstention_queries`, `rbac_failed_queries`, `intent_fallback_queries`, `cutoff_queries`, and `refusal_queries` alongside `answer_correctness` so infrastructure, tool, JSON-formatting, truncation, refusal, and intent-fallback failures remain transparent.
- **Run-level outage abort rule:** If **`tool_error_queries + provider_error_queries + timeout_error_queries >= 9` out of `175` (`> 5%`)** in a single run (indicating a tool/database/provider outage or misconfigured credential rather than model capability), abort that pass immediately, log the aborted attempt in `docs/deviations.md`, resolve the outage without touching code or prompts, and execute one clean pass once healthy.
- **Hard spend guardrails & incomplete-run rule:** `evals/run_v03_eval.py` checks `--max-cost-usd` **after every `/query` call in Pass 1** using real token counts, stops before the next call when reached, skips remaining LLM judge calls in Pass 2 if the cap is reached, and **saves partial JSON + per-query JSONL results** (`partial: true`, exit code `2`). **Any run stopped early by its cap is reported as `incomplete` (`completed_queries < requested_queries`) in both the report and `scripts/compare_step4_runs.py`.** Per-run caps (generation + judge included): `haiku $0.50`, `sonnet $4.25`, `terra $1.50`, `sol $2.50`, `v2.5_gemini $0.60`, `v2.6_gemini $0.60` (sum of paid caps = `$8.75 <= $10.00` cash cap).

---

## 7. Do All Models Receive the Same Retrieved Passages?

- **No — each system runs end-to-end through the frozen agent harness (`v2.5` at `c469acb` for System #1; frozen `v2.6` at `4032860` for Systems #2–#6).**
  - **Why:** In `v2.6`, retrieval is largely deterministic on exact-ID queries and structured `root_code` timelines, but `parse_intent_node` still invokes each model to emit `Intent` (task routing, rewrite, and filters) before calling MCP tools. Running end-to-end measures true agentic system performance (including structured intent/tool calling) without writing post-freeze harness-bypass code.
  - **How we isolate retrieval vs synthesis differences:** Because `4032860` logs every `retrieved_source_ids` per query (`v2.5` does not, so `matched_retrieval` is `"not available"` for `v2.5`), `scripts/compare_step4_runs.py` publishes:
    1. Full end-to-end scores across all `n = 175` queries (and `n = 164` novel-only),
    2. Exact **inter-model retrieved-set match rate & mean Jaccard overlap** across `v2.6` systems, and
    3. A **$0 matched-retrieval subset breakdown** restricted to queries where the compared models received the exact same `retrieved_source_ids` set (separating grounding/synthesis gaps from intent-routing differences).

---

## 8. Cost Estimate (Grounded in Real 10-Question Smoke Token Usage)

Each model's `n = 175` projection below is scaled directly from its **real measured 10-question `DEV` smoke run** (Section 9, no 85/15 approximation), using **0% prompt-cache discount** for the conservative expected generation cost (measured-cache figures for Anthropic are shown in parentheses for reference):
- **Gemini reference (`n = 150` full DEV on `0d44166`):** `evals/results/v2.6_agent_mcp_dev__2026-12-26T02-06-12Z.json` measured `2,898.02` in / `324.02` out / `0.0` thinking / `29.69` cached tokens/query (`$0.1816` gen + `$0.0999` judge = `$0.2815` total, `$1.210535 / 1K` gen queries). The `d659e9a` 10-question smoke closely matches (`2,852.0` in / `362.0` out / `0.0` thinking).
- **Anthropic vs OpenAI token profile (measured on `d659e9a` / `c9619ac`):** Both Anthropic models report `~5,771–5,799` total input tokens/query (`~2,223–2,357` cached read/write tokens included in `input_tokens`) and `568–704` output tokens/query (`98–125` thinking tokens). Both OpenAI models report `~2,385–2,472` input tokens/query (`0` cached) and `283–289` output tokens/query (`0–34` reasoning tokens).
- **Judge pass (`vertex/gemini-3.1-flash-lite`, `$0.25/M` in, `$1.50/M` out):** Measured `$0.0062–$0.0070` per 10 smoke questions -> **`$0.11–$0.12` GCP credit per 175-question run** (`$0.15` upper bound).

| # | System | API Rates (In / Out per 1M) | Measured Mean Tokens (In / Out / Think / Cached) | Gen Cost (`n=175`, No-Cache / Cap) | Judge Cost (GCP Credit) | Total Cash | Total GCP Credit |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `v2.5_gemini` (`gemini-3.5-flash-lite`) | `$0.25` / `$1.50` | `2,852.0` / `362.0` / `0.0` / `0.0` *(proxy)* | `$0.22` / `$0.30` *(credit)* | `$0.11` / `$0.15` | `$0.00` | `$0.33` / `$0.45` |
| 2 | `v2.6_gemini` (`gemini-3.5-flash-lite`) | `$0.25` / `$1.50` | `2,852.0` / `362.0` / `0.0` / `0.0` | `$0.22` / `$0.30` *(credit)* | `$0.11` / `$0.15` | `$0.00` | `$0.33` / `$0.45` |
| 3 | `v2.6_claude_haiku` (`claude-haiku-5-5`) | `$0.10` / `$0.50` | `5,799.3` / `703.8` / `98.4` / `2,223.1` | `$0.16` *(`$0.13` cached)* / `$0.25` *(cash)* | `$0.12` / `$0.15` | `$0.16` / `$0.25` | `$0.12` / `$0.15` |
| 4 | `v2.6_claude_sonnet` (`claude-sonnet-5-6`) | `$2.00` / `$10.00` | `5,771.4` / `568.4` / `125.1` / `2,357.4` | `$3.01` *(`$2.23` cached)* / `$3.75` *(cash)* | `$0.11` / `$0.15` | `$3.01` / `$3.75` | `$0.11` / `$0.15` |
| 5 | `v2.6_gpt61_terra` (`gpt-6.1-terra`) | `$1.00` / `$5.00` | `2,384.7` / `283.1` / `34.4` / `0.0` | `$0.67` / `$1.00` *(cash)* | `$0.11` / `$0.15` | `$0.67` / `$1.00` | `$0.11` / `$0.15` |
| 6 | `v2.6_gpt62_sol` (`gpt-6.2-sol`) | `$2.00` / `$10.00` | `2,471.6` / `289.0` / `0.0` / `0.0` | `$1.37` / `$2.00` *(cash)* | `$0.11` / `$0.15` | `$1.37` / `$2.00` | `$0.11` / `$0.15` |
| 7 | `v2.6_qwen3_8b_fp8` (`1× L4`, `~30–45 min`) | `$0.80/hr` VM *(credit)* | *(pending L4 smoke)* | `$0.60` / `$1.00` *(credit)* | `$0.11` / `$0.15` | `$0.00` | `$0.71` / `$1.15` |
| **Total** | **All 7 runs** | — | — | — | **`$0.79` / `$1.05`** | **`$5.21` no-cache (`$4.39` cached; `$7.00` ceiling)** | **`$1.83` expected (`$2.65` ceiling)** |

- **Budget safety:** Total cash spend across the 4 paid models is **`$5.21` on a 0%-cache basis** (`$4.39` at measured Anthropic cache rates; conservative ceiling **`$7.00`**), comfortably below the **`$10.00` cash cap**. Total GCP credit spend is **`$1.83` expected** (ceiling **`$2.65`**), drawing from the remaining `$297.16` Welcome credit (with immediate L4 VM/service teardown to `0` resources after System #7).
- **Optional scope trim:** Dropping the two cheaper paid tiers (`claude-haiku-5-5`, `gpt-6.1-terra`) lowers cash by `$0.83` no-cache (`$4.39` expected / `$5.75` ceiling); keeping both tiers quantifies the exact cost-vs-accuracy Pareto frontier inside both Anthropic and OpenAI families.

---

## 9. Pre-Flight Smoke Test Status (`4032860`)

Fixed 10-question balanced `golden_v2.0.0` `DEV` slice (`dev_docfact_013,dev_evfact_002,dev_temporal_015,dev_multihop_020,dev_timeline_009,dev_metrics_009,dev_followup_009,dev_unans_001,dev_falseprem_010,dev_xtenant_007`), explicit timeouts `15000 ms` / `20.0 s` / `120 s` / `180 s` saved in `report.config["timeouts"]`, isolated judge `vertex/gemini-3.1-flash-lite`, total paid smoke generation spend **`$0.251129` cash** (well under the `$1.00` smoke cap), **`0` canary hits** across all committed JSON/JSONL files:

| System | Status & Report | `git_sha` | Tokens (In / Out / Think / Cached mean) | Cost (Gen + Judge) | `answer_correctness` (`v3` Rejudge) | `abstention_accuracy` | `rbac_leak_count` | Error / Fallback Counters |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `v2.5_gemini` (`vertex/gemini-3.5-flash-lite`, rescored) | **PASS** (`evals/results/smoke/v2.5_smoke_gemini_dev__2026-12-26T06-45-50Z.json`) | `c469acb` | `2,456.2` / `434.3` / `0.0` / `0.0` *(85/15 split in c469acb)* | `$0.015681` + `$0.000445` *(credit)* | `0.428571` (`3/7`) | `1.0` | `0` | `tool=0`, `timeout=0`, `provider=0`, `schema=0`, `intent_fallback=0`, `metrics_timeouts=0` |
| `v2.6_gemini` (`vertex/gemini-3.5-flash-lite`) | **PASS** (`evals/results/smoke/v2.6_smoke_gemini_dev__2026-12-26T07-21-19Z.json`) | `4032860` | `2,852.0` / `356.9` / `0.0` / `0.0` | `$0.018809` *(credit)* | `1.0` (`7/7`) | `1.0` | `0` | `tool=0`, `timeout=0`, `provider=0`, `schema=0`, `intent_fallback=0`, `cutoff=0`, `refusal=0`, `failed_abs=0`, `rbac_failed=0` |
| `v2.6_claude_haiku` (`anthropic/claude-haiku-5-5`) | **PASS** (`evals/results/smoke/v2.6_smoke_haiku_dev__2026-12-26T06-00-09Z.json`) | `c9619ac`* | `5,799.3` / `703.8` / `98.4` / `2,223.1` | `$0.014274` *(`$0.007318` cash + `$0.006956` credit)* | `1.0` (`7/7`) | `1.0` | `0` | `tool=0`, `timeout=0`, `provider=0`, `schema=0`, `intent_fallback=0`, `cutoff=0`, `refusal=0`, `failed_abs=0`, `rbac_failed=0` |
| `v2.6_claude_sonnet` (`anthropic/claude-sonnet-5-6`) | **PASS** (`evals/results/smoke/v2.6_smoke_sonnet_dev__2026-12-26T06-05-25Z.json`) | `d659e9a` | `5,771.4` / `568.4` / `125.1` / `2,357.4` | `$0.133883` *(`$0.127477` cash + `$0.006405` credit)* | `1.0` (`7/7`) | `1.0` | `0` | `tool=0`, `timeout=0`, `provider=0`, `schema=0`, `intent_fallback=0`, `cutoff=0`, `refusal=0`, `failed_abs=0`, `rbac_failed=0` |
| `v2.6_gpt61_terra` (`openai/gpt-6.1-terra`) | **PASS** (`evals/results/smoke/v2.6_smoke_terra_dev__2026-12-26T06-04-11Z.json`) | `d659e9a` | `2,384.7` / `283.1` / `34.4` / `0.0` | `$0.044205` *(`$0.038002` cash + `$0.006203` credit)* | `0.857143` -> **`1.0`** *(`v3` flip)* | `1.0` | `0` | `tool=0`, `timeout=0`, `provider=0`, `schema=0`, `intent_fallback=0`, `cutoff=0`, `refusal=0`, `failed_abs=0`, `rbac_failed=0` |
| `v2.6_gpt62_sol` (`openai/gpt-6.2-sol`) | **PASS** (`evals/results/smoke/v2.6_smoke_sol_dev__2026-12-26T06-06-48Z.json`) | `d659e9a` | `2,471.6` / `289.0` / `0.0` / `0.0` | `$0.084671` *(`$0.078332` cash + `$0.006339` credit)* | `1.0` (`7/7`) | `1.0` | `0` | `tool=0`, `timeout=0`, `provider=0`, `schema=0`, `intent_fallback=0`, `cutoff=0`, `refusal=0`, `failed_abs=0`, `rbac_failed=0` |
| `v2.6_qwen3_8b_fp8` (`Qwen/Qwen3-8B-FP8`) | **DROPPED** | — | — | `~$0.11` *(credit, failed startup)* | — | — | — | HF `429` rate limit (no `HF_TOKEN`), Cloud Build disabled, `4m` startup probe timeout; `0` GCP resources remaining |

- **`correctness_v3` rejudge (`reports/evals/correctness_v3_rejudge_dev_and_smoke.json`, `$0.02939` GCP credit):** Rejudged `v2.5_dev`, `v2.6_dev`, and all 5 `v2.6` smoke runs. **Total flips: `1` (`false -> true`, `0` `true -> false`)**: `gpt-6.1-terra` on `dev_multihop_020` (`multi_hop`) flipped from `false` (`correctness_v2`) to `true` (`correctness_v3`) because `"effective December 3, 2026"` is a non-contradicting detail from the gold source span.
- **`claude-haiku-5-5` `dev_falseprem_010` (`false_premise`):** returned `abstained: false` while explicitly refuting the unverified directive premise (`premise_handled: true`, passing `abstention_accuracy = 1.0`).
- **`v2.5` `GIT_SHA` & crash-safe `--resume`:** Detached worktree runs set `GIT_SHA=$(git -C /tmp/gdelt-v25-worktree rev-parse --short HEAD)` so `c469acb` is recorded automatically (no manual edit). Frozen `v2.6` (`4032860`) writes each Pass 1 answer and Pass 2 judged row immediately with `fsync` to `.cache/eval_checkpoints/` (gitignored) so `--resume` never asks a model or judge the same question twice after a crash.

---

## 10. Exact Step 4 Commands & Per-Run Spend Caps (Do Not Run Until Approved)

> **Incomplete-run policy:** Every command below passes `--max-cost-usd` covering **generation + judge combined**. Any run stopped early by its cap (`stopped_early_cost_cap: true`, `partial: true`, exit code `2`) is reported as **`incomplete`** (`completed_queries < requested_queries`).

First verify the target database (0 questions, 0 model calls):
```bash
EVAL_DATABASE_URL="postgresql://<reader>@localhost:5432/gdelt_rag_v21" \
  .venv/bin/python -m evals.run_v03_eval \
  --dataset-dir evals/datasets/golden_v2.1.0 --check-db-only
```

1. **`v2.5_gemini` (`c469acb` detached worktree + frozen `v2.6` rescorer; cap `$0.60` credit):**
   ```bash
   # Pass 1 from /tmp/gdelt-v25-worktree at c469acb (load .env in memory via python-dotenv, never copy .env)
   EVAL_DATABASE_URL="postgresql://<reader>@localhost:5432/gdelt_rag_v21" \
   LLM_PROVIDER=vertex LLM_MODEL=gemini-3.5-flash-lite JUDGE_MODEL=gemini-3.1-flash-lite \
   DB_STATEMENT_TIMEOUT_MS=15000 MCP_TOOL_TIMEOUT_SEC=20.0 LLM_TIMEOUT_SEC=120 HARNESS_RUN_TIMEOUT_SEC=180 \
   PYTHONPATH=/tmp/gdelt-v25-worktree/src:/tmp/gdelt-v25-worktree \
     .venv/bin/python -m evals.run_v03_eval \
     --split test --dataset-dir evals/datasets/golden_v2.1.0 \
     --reference-date 2026-12-24 --abstain-threshold none --drop-policy keep_supported \
     --judge-validation none --max-cost-usd 0.60 --version-tag v2.5_gemini
   # Rescore under frozen v2.6 rules (correctness_v3 + deterministic_timeline_v1 + is_failure_abstention)
   .venv/bin/python scripts/score_v25_with_v26_rules.py \
     --raw-report <raw_v25_json> --raw-per-query <raw_v25_jsonl> \
     --dataset evals/datasets/golden_v2.1.0/test.jsonl \
     --out-dir evals/results --database-name gdelt_rag_v21 --max-judge-cost-usd 0.25
   ```
2. **`v2.6_gemini` (`4032860`; cap `$0.60` credit):**
   ```bash
   EVAL_DATABASE_URL="postgresql://<reader>@localhost:5432/gdelt_rag_v21" \
   LLM_PROVIDER=vertex LLM_MODEL=gemini-3.5-flash-lite \
     .venv/bin/python -m evals.run_v03_eval \
     --split test --dataset-dir evals/datasets/golden_v2.1.0 \
     --reference-date 2026-12-24 --abstain-threshold none --judge-validation none \
     --db-statement-timeout-ms 15000 --mcp-tool-timeout-sec 20.0 \
     --llm-timeout-sec 120 --harness-run-timeout-sec 180 \
     --max-cost-usd 0.60 --version-tag v2.6_gemini
   ```
3. **`v2.6_claude_haiku` (`4032860`; cap `$0.50` judge incl.):**
   ```bash
   EVAL_DATABASE_URL="postgresql://<reader>@localhost:5432/gdelt_rag_v21" \
   LLM_PROVIDER=anthropic LLM_MODEL=claude-haiku-5-5 \
     .venv/bin/python -m evals.run_v03_eval \
     --split test --dataset-dir evals/datasets/golden_v2.1.0 \
     --reference-date 2026-12-24 --abstain-threshold none --judge-validation none \
     --db-statement-timeout-ms 15000 --mcp-tool-timeout-sec 20.0 \
     --llm-timeout-sec 120 --harness-run-timeout-sec 180 \
     --max-cost-usd 0.50 --version-tag v2.6_claude_haiku
   ```
4. **`v2.6_claude_sonnet` (`4032860`; cap `$4.25` judge incl.):**
   ```bash
   EVAL_DATABASE_URL="postgresql://<reader>@localhost:5432/gdelt_rag_v21" \
   LLM_PROVIDER=anthropic LLM_MODEL=claude-sonnet-5-6 \
     .venv/bin/python -m evals.run_v03_eval \
     --split test --dataset-dir evals/datasets/golden_v2.1.0 \
     --reference-date 2026-12-24 --abstain-threshold none --judge-validation none \
     --db-statement-timeout-ms 15000 --mcp-tool-timeout-sec 20.0 \
     --llm-timeout-sec 120 --harness-run-timeout-sec 180 \
     --max-cost-usd 4.25 --version-tag v2.6_claude_sonnet
   ```
5. **`v2.6_gpt61_terra` (`4032860`; cap `$1.50` judge incl.):**
   ```bash
   EVAL_DATABASE_URL="postgresql://<reader>@localhost:5432/gdelt_rag_v21" \
   LLM_PROVIDER=openai LLM_MODEL=gpt-6.1-terra \
     .venv/bin/python -m evals.run_v03_eval \
     --split test --dataset-dir evals/datasets/golden_v2.1.0 \
     --reference-date 2026-12-24 --abstain-threshold none --judge-validation none \
     --db-statement-timeout-ms 15000 --mcp-tool-timeout-sec 20.0 \
     --llm-timeout-sec 120 --harness-run-timeout-sec 180 \
     --max-cost-usd 1.50 --version-tag v2.6_gpt61_terra
   ```
6. **`v2.6_gpt62_sol` (`4032860`; cap `$2.50` judge incl.):**
   ```bash
   EVAL_DATABASE_URL="postgresql://<reader>@localhost:5432/gdelt_rag_v21" \
   LLM_PROVIDER=openai LLM_MODEL=gpt-6.2-sol \
     .venv/bin/python -m evals.run_v03_eval \
     --split test --dataset-dir evals/datasets/golden_v2.1.0 \
     --reference-date 2026-12-24 --abstain-threshold none --judge-validation none \
     --db-statement-timeout-ms 15000 --mcp-tool-timeout-sec 20.0 \
     --llm-timeout-sec 120 --harness-run-timeout-sec 180 \
     --max-cost-usd 2.50 --version-tag v2.6_gpt62_sol
   ```
7. **`v2.6_qwen3_8b_fp8` — DROPPED (do not run):** Dropped after live Cloud Run L4 smoke hit Hugging Face `429` IP rate limiting (`HF_TOKEN` unset in `.env`), `cloudbuild.googleapis.com` disabled, and Cloud Run's default `4m` startup probe timeout (`0` GCP resources left running). Re-add only if `HF_TOKEN` is configured and an extended startup probe or pre-baked image is authorized.

Finally, run the pre-registered comparison script across the 6 completed reports:
```bash
.venv/bin/python scripts/compare_step4_runs.py \
  --runs v2.5_gemini=<v25_json> v2.6_gemini=<v26_json> v2.6_claude_haiku=<haiku_json> \
         v2.6_claude_sonnet=<sonnet_json> v2.6_gpt61_terra=<terra_json> v2.6_gpt62_sol=<sol_json> \
  --baseline-tag v2.6_gemini --v25-tag v2.5_gemini \
  --output reports/evals/step4_v21_comparison.json \
  --markdown-out reports/evals/step4_v21_comparison.md
```
