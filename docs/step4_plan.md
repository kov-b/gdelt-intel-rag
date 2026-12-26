# Step 4 Evaluation Plan — Sealed `golden_v2.1.0` Multi-Model & `v2.5` vs `v2.6` Benchmark

> **Pre-registration notice:** This plan is written and committed **before opening or running any system on `evals/datasets/golden_v2.1.0/`**. No code, prompts, retrieval rules, or thresholds may be tuned on `golden_v2.1.0` before or after execution.

---

## 1. Frozen Code Commits & Immutability

| Role | Git Commit | Scope |
| --- | --- | --- |
| **Frozen `v2.6` code commit** | **`0456888`** (`0456888ddc156876991ac17ceff12222c8b8c2f2`) | Final `v2.6` harness plus Step 4 pre-flight fixes (OpenAI `gpt-6.2-sol`/`gpt-6.1-terra` reasoning client & strict JSON schema normalizer, Anthropic thinking client omitting `temperature` with `output_config.effort` + `output_config.format` `json_schema` + `schema_enforcement_failed` + `usage.output_tokens_details.thinking_tokens`, isolated `vertex/gemini-3.1-flash-lite` judge startup guard, Pass 1 `--max-cost-usd` enforcement saving partial results, `correctness_v2` ISO country codes, `abstain_reason`-only `is_failure_abstention`, explicit timeout env/CLI flags saved in `report.config["timeouts"]`, real per-query token accounting). Zero edits to `src/`, `evals/`, or `config/tools.lock.json` are allowed after `0456888`. |
| **`v2.5` baseline commit** | **`c469acb`** (last `main` commit before PR #16) | Executed from a clean read-only `git worktree` at `c469acb` against the same `snap_v21` database, with matching timeout/judge env vars (Section 3), then scored under the identical `0456888` rules (`RETRIEVAL_SCORED_CATEGORIES` excl. `metrics`, `deterministic_timeline_v1` in code for timelines, `correctness_v2` on `vertex/gemini-3.1-flash-lite`, and `is_failure_abstention`). |

- **Non-logic pricing catalog note:** Adding Anthropic/OpenAI/Qwen entries to `config/pricing.yaml` before launching Step 4 does not alter `config_hash`, prompts, retrieval, or scoring; `git diff 0456888 -- src/ evals/ config/tools.lock.json` must remain empty throughout Step 4.

---

## 2. Dataset Provenance, Limitations & Leakage Disclosure (`golden_v2.1.0`)

- **Dataset:** `evals/datasets/golden_v2.1.0/test.jsonl` (`n = 175` items, post-cutoff snapshot `snap_v21`, event window `2026-12-15` to `2026-12-24`, `reference_date = 2026-12-24`, `0` gold document overlap with `golden_v2.0.0`).
- **Templated questions & non-human labels (`human_evidence: false`):** `golden_v2.1.0` uses **templated questions** (exact-ID lookup for `ACM-####` / `BTB-####` / `cls_<hex>`, SQL metrics aggregates, and structured country / CAMEO root code / date timeline queries) labelled with **AI-assisted labels (`label_source: "ai:kov"`, `human_evidence: false`)**. Results measure generalization to fresh post-cutoff events and documents under those templates — **not** open-ended organic user queries and **not** independent human-gold evaluation.
- **Repeated access-control questions (`11` items):** **11 of the access-control (`cross_tenant_rbac` / `cross_role_rbac`) questions in `golden_v2.1.0` repeat `golden_v2.0.0` questions.** Security pass rates on those 11 items are therefore **not** unseen generalization. Every Step 4 table will report:
  1. Full sealed set (`n = 175`), and
  2. **Novel-only slice (`n = 164`)** excluding the 11 repeated access-control questions (plus novel-only RBAC leak count separately).

---

## 3. Exact Systems & Models (7 Runs, 1 Pass Each)

All 7 runs share the same `snap_v21` PostgreSQL database, `EVAL_LLM_CACHE=false`, `reference_date=2026-12-24`, unified timeouts (`llm_timeout_sec = 120 s`, `harness_run_timeout_sec = 180 s`, `db_statement_timeout_ms = 15000`, `mcp_tool_timeout_sec = 20.0`, eval HTTP client `210 s` on `14046af`), explicit `llm_reasoning_effort = "low"` for reasoning/thinking models (with `temperature` omitted where required by the provider API, and raised output caps `2048` / `4096` / `8192` so thinking tokens never truncate JSON), and the same isolated scoring stack (`deterministic_timeline_v1` in code for all `timeline` rows; `correctness_v2` with ISO country codes `CA`=Canada, `IN`=India, `DE`=Germany; judge strictly enforced as `vertex/gemini-3.1-flash-lite` regardless of generator provider).

- **`v2.5` (`c469acb`) environment variables, fixed metrics timeout & judge confirmation:** Pass 1 at `c469acb` runs with all four timeout env vars explicitly set: `DB_STATEMENT_TIMEOUT_MS=15000`, `MCP_TOOL_TIMEOUT_SEC=20.0`, `LLM_TIMEOUT_SEC=120`, and `HARNESS_RUN_TIMEOUT_SEC=180` (same explicit values are set on all `7` runs and recorded in `report.config["timeouts"]`). **Fixed `3`-second metrics limit:** `c469acb` has a hard-coded `SET LOCAL statement_timeout = 3000` on `query_event_metrics` queries in `src/gdelt_intel/mcp_server/tools.py` line `364` that env vars cannot change. Step 4 will explicitly report any `v2.5` `metrics` row that times out, and will show the `v2.5` vs `v2.6` comparison **both with and without** those timed-out rows. Confirmed in `c469acb:evals/run_v03_eval.py`: `judge_llm = build_llm_client(cfg, model_override=cfg.judge_model)` builds `vertex/gemini-3.1-flash-lite` because `LLM_PROVIDER=vertex` and `JUDGE_MODEL=gemini-3.1-flash-lite` (note: `c469acb`'s inner ASGI `httpx.AsyncClient` timeout stays `60 s`, which is ample for non-thinking `gemini-3.5-flash-lite`). After Pass 1, `v2.5` answers are scored under frozen `v2.6` `correctness_v2` + `deterministic_timeline_v1` + `is_failure_abstention` on `vertex/gemini-3.1-flash-lite`.

| # | System Tag | Harness Commit | Provider | Exact Model ID | Funding Source |
| --- | --- | --- | --- | --- | --- |
| 1 | `v2.5_gemini` | `c469acb` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) |
| 2 | `v2.6_gemini` | `0456888` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) |
| 3 | `v2.6_claude_haiku` | `0456888` | `anthropic` | `claude-haiku-5-5` | Cash (Anthropic API) |
| 4 | `v2.6_claude_sonnet` | `0456888` | `anthropic` | `claude-sonnet-5-6` | Cash (Anthropic API) |
| 5 | `v2.6_gpt61_terra` | `0456888` | `openai` | `gpt-6.1-terra` *(replaces retired `gpt-5-mini`)* | Cash (OpenAI API) |
| 6 | `v2.6_gpt62_sol` | `0456888` | `openai` | `gpt-6.2-sol` *(replaces retired `gpt-5`)* | Cash (OpenAI API) |
| 7 | `v2.6_qwen3_8b_fp8` | `0456888` | `self_hosted` (`vLLM v0.11.0`, `1× NVIDIA L4`) | `Qwen/Qwen3-8B-FP8` | GCP credits (`$0` cash) |

- **Judge caveat:** `gemini-3.1-flash-lite` scores non-timeline `correctness_v2` and `faithfulness_v3` across all 7 runs. Because Gemini judges Gemini alongside Claude, GPT, and Qwen, self-family judge bias is a known caveat for LLM-judged non-timeline rows; deterministic metrics (`timeline` correctness, `recall@5`, `hit@5`, `abstention_accuracy`, `citation_validity`, and `rbac_leak_count`) have zero judge bias. `faithfulness_observed` will be reported as raw/unadjusted (`faithfulness_corrected: null`) until independent human `Z6-eval` labels exist.

---

## 4. Main Metric & Secondary Metrics

- **Main metric (primary endpoint):** **`answer_correctness`** across all answerable items (`category in ANSWERABLE_CATEGORIES`), where:
  - `timeline` rows are scored **in code** via `deterministic_timeline_v1` (exact cluster-ID set match, non-decreasing dates, any intra-day permutation allowed, exact entry date match when listed).
  - Non-timeline answerable rows are scored via `correctness_v2` (`gemini-3.1-flash-lite`, clarifying that two-letter place codes are ISO country codes: `CA` = Canada, `IN` = India, `DE` = Germany).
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
  - `v2.6_gemini` (`0456888`) vs `v2.5_gemini` (`c469acb`) on matched `qid`s.
  - Tests: paired bootstrap `95%` CI (`B = 10,000`, seed `42`) + exact two-sided McNemar test on `answer_correctness` (main metric) and on `recall@5` / `hit@5` (excl. `metrics`).
  - **Decision rule:** Claim an improvement **only** if the paired `95%` CI strictly excludes `0` (`lo > 0` for higher-is-better; `hi < 0` for `false_abstention_rate`).
- **Secondary exploratory comparisons (Experiment 4B — Cross-Model on Frozen `v2.6`):**
  - Each of the 5 other `v2.6` models (`claude-haiku-5-5`, `claude-sonnet-5-6`, `gpt-6.1-terra`, `gpt-6.2-sol`, `Qwen/Qwen3-8B-FP8`) paired against `v2.6_gemini`, plus frontier-vs-budget pairs (`claude-sonnet-5-6` vs `claude-haiku-5-5`; `gpt-6.2-sol` vs `gpt-6.1-terra`).
  - Report paired bootstrap `95%` CIs + exact two-sided McNemar `p`-values with **Holm-Bonferroni** family-wise error adjustment (`alpha = 0.05`) across the 5 comparisons against `v2.6_gemini`.

---

## 6. One Run Per System & Failed-Call Handling

- **Strictly one run per system:** Each of the 7 systems executes **once** end-to-end with `EVAL_LLM_CACHE=false` and `temperature=0.0`. No cherry-picking, no prompt edits, and no selective re-execution of failing questions. All 7 full JSON reports and redacted per-query JSONL logs (`retrieved_source_ids`, `cited_source_ids`, error reasons) will be committed unchanged.
- **Transient error retries:** Existing client retry logic handles transient transport/HTTP errors (`408`, `429`, `500`, `502`, `503`, `504`, `529`, timeouts) up to `max_retries=4` (`llm_timeout_sec = 120 s`, `harness_run_timeout_sec = 180 s`, eval HTTP client `210 s`) with jittered exponential backoff and fail-fast on hard quota/spend-cap `429` responses.
- **Failed calls after retries / schema parse failures:**
  - Never dropped from the denominator and never manually re-run per item.
  - Inside the agent, an unrecovered failure fails closed to `abstained=true` (`abstain_reason="tool_server_unavailable"`, `"provider_unavailable"`, `"schema_error"`, `"max_tokens_cutoff"`, `"run_timeout"`, or `"generation_error"`). `is_failure_abstention` checks **strictly `abstain_reason`**: only those terminal failure abstentions score `0.0` on `abstention_accuracy` and count as `rbac_failed_queries` (never RBAC passes). If `parse_intent` or `reformulate` fell back to rules earlier and the answer step then declined cleanly, it counts as a valid abstention and RBAC pass while still incrementing `intent_fallback_queries`.
  - Every run explicitly reports `tool_error_queries`, `timeout_error_queries`, `provider_error_queries`, `schema_error_queries`, `failed_abstention_queries`, `rbac_failed_queries`, `intent_fallback_queries`, `cutoff_queries`, and `refusal_queries` alongside `answer_correctness` so infrastructure, tool, JSON-formatting, truncation, refusal, and intent-fallback failures remain transparent.
- **Run-level outage abort rule:** If **`tool_error_queries + provider_error_queries + timeout_error_queries >= 9` out of `175` (`> 5%`)** in a single run (indicating a tool/database/provider outage or misconfigured credential rather than model capability), abort that pass immediately, log the aborted attempt in `docs/deviations.md`, resolve the outage without touching code or prompts, and execute one clean pass once healthy.
- **Hard spend guardrails:** `evals/run_v03_eval.py` checks `--max-cost-usd` **after every `/query` call in Pass 1** using real token counts, stops before the next call when reached, skips remaining LLM judge calls in Pass 2 if the cap is reached, and **saves partial JSON + per-query JSONL results** (`partial: true`, exit code `2`). Combined Step 4 caps are **`<= $10.00` cash** and **`<= $5.00` GCP credits**.

---

## 7. Do All Models Receive the Same Retrieved Passages?

- **No — each system runs end-to-end through the frozen agent harness (`v2.5` at `c469acb` for System #1; frozen `v2.6` at `0456888` for Systems #2–#7).**
  - **Why:** In `v2.6`, retrieval is largely deterministic on exact-ID queries and structured `root_code` timelines, but `parse_intent_node` still invokes each model to emit `Intent` (task routing, rewrite, and filters) before calling MCP tools. Running end-to-end measures true agentic system performance (including structured intent/tool calling) without writing post-freeze harness-bypass code.
  - **How we isolate retrieval vs synthesis differences:** Because `0456888` logs every `retrieved_source_ids` per query, the Step 4 report will publish:
    1. Full end-to-end scores across all `n = 175` queries (and `n = 164` novel-only),
    2. Exact **inter-model retrieved-set match rate & mean Jaccard overlap** across `v2.6` systems, and
    3. A **$0 matched-retrieval subset breakdown** restricted to queries where the compared models received the exact same `retrieved_source_ids` set (separating grounding/synthesis gaps from intent-routing differences).

---

## 8. Cost Estimate (Grounded in Real Measured `0d44166` DEV Token Usage)

Baseline **real measured** token volume captured on frozen commit `0d44166` (`evals/results/v2.6_agent_mcp_dev__2026-12-26T02-06-12Z.json`, `n = 150`, no 85/15 approximation):
- **Generation totals & averages (`n = 150`):** `2,898.02` input tokens/query (`434,703` total), `324.02` output tokens/query (`48,603` total), `0.0` thinking tokens/query, `29.69` cached input tokens/query (`4,453` total). Real cost: **`$1.210535 / 1K` queries** (`$0.1816` generation + `$0.0999` judge = **`$0.2815` total** on `n = 150`; compare pre-fix 85/15 estimate `$1.411657 / 1K` / `$0.3115`, which overestimated output tokens by `+49.5%`).
- **Scaled to `golden_v2.1.0` (`n = 175`, zero prompt-cache discount assumed):** `~0.507M` input tokens and `~0.057M` output tokens expected for non-thinking Gemini. For `effort="low"` thinking models (`claude-haiku-5-5`, `claude-sonnet-5-6`, `gpt-6.1-terra`, `gpt-6.2-sol`), the table below applies a **`2×` expected / `3×` cap output-token allowance** until their 10-question live smoke tests measure real thinking-token counts.
- **Judge pass (`vertex/gemini-3.1-flash-lite`, `\$0.25/M` in, `\$1.50/M` out):** Timelines (`15` items) cost `\$0.00` in code; remaining `~125` correctness + `~140` faithfulness calls measured `~\$0.10` on `n = 150` -> **`~\$0.12` GCP credit per run** (`\$0.15` upper bound on `n = 175`).

| # | System | API Rates (In / Out per 1M) | Gen Cost (Expected / Cap) | Judge Cost (GCP Credit) | Total Cash | Total GCP Credit |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `v2.5_gemini` (`gemini-3.5-flash-lite`) | `$0.25` / `$1.50` | `$0.21` / `$0.30` *(credit)* | `$0.12` / `$0.15` | `$0.00` | `$0.33` / `$0.45` |
| 2 | `v2.6_gemini` (`gemini-3.5-flash-lite`) | `$0.25` / `$1.50` | `$0.21` / `$0.30` *(credit)* | `$0.12` / `$0.15` | `$0.00` | `$0.33` / `$0.45` |
| 3 | `v2.6_claude_haiku` (`claude-haiku-5-5`) | `$0.10` / `$0.50` | `$0.11` / `$0.20` *(cash)* | `$0.12` / `$0.15` | `$0.11` / `$0.20` | `$0.12` / `$0.15` |
| 4 | `v2.6_claude_sonnet` (`claude-sonnet-5-6`) | `$2.00` / `$10.00` | `$2.15` / `$3.00` *(cash)* | `$0.12` / `$0.15` | `$2.15` / `$3.00` | `$0.12` / `$0.15` |
| 5 | `v2.6_gpt61_terra` (`gpt-6.1-terra`) | `$1.00` / `$5.00` | `$1.07` / `$1.55` *(cash)* | `$0.12` / `$0.15` | `$1.07` / `$1.55` | `$0.12` / `$0.15` |
| 6 | `v2.6_gpt62_sol` (`gpt-6.2-sol`) | `$2.00` / `$10.00` | `$2.15` / `$3.00` *(cash)* | `$0.12` / `$0.15` | `$2.15` / `$3.00` | `$0.12` / `$0.15` |
| 7 | `v2.6_qwen3_8b_fp8` (`1× L4`, `~30–45 min`) | `$0.80/hr` VM *(credit)* | `$0.60` / `$1.00` *(credit)* | `$0.12` / `$0.15` | `$0.00` | `$0.72` / `$1.15` |
| **Total** | **All 7 runs** | — | — | **`$0.84` / `$1.05`** | **`$5.48` expected (`$7.75` ceiling)** | **`$1.86` expected (`$2.65` ceiling)** |

- **Budget safety:** Total expected cash spend is **`$5.48`** (conservative no-cache ceiling **`$7.75`**), comfortably below the **`$10.00` cash cap**. Total expected GCP credit spend is **`$1.86`** (ceiling **`$2.65`**), drawing from the remaining `$297.16` Welcome credit (with immediate L4 VM/service teardown to `0` resources after System #7).
- **Optional scope trim:** If you prefer only one model per paid provider (`claude-sonnet-5-6` + `gpt-6.2-sol` only, dropping the two cheaper tiers), cash drops by `~$1.18` expected (`$4.30` expected / `$6.00` ceiling); keeping both tiers quantifies the exact cost-vs-accuracy Pareto frontier inside both Anthropic and OpenAI families.

---

## 9. Pre-Flight Smoke Test Status (`0456888`)

Fixed 10-question balanced `golden_v2.0.0` `DEV` slice (`dev_docfact_013,dev_evfact_002,dev_temporal_015,dev_multihop_020,dev_timeline_009,dev_metrics_009,dev_followup_009,dev_unans_001,dev_falseprem_010,dev_xtenant_007`), explicit timeouts `15000 ms` / `20.0 s` / `120 s` / `180 s` saved in `report.config["timeouts"]`:

| System | Status | Tokens (In / Out / Think / Cached mean) | Cost | `answer_correctness` | `abstention_accuracy` | `rbac_leak_count` | Error / Fallback Counters |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `v2.6_gemini` (`vertex/gemini-3.5-flash-lite`) | **PASS** (`evals/results/smoke/v2.6_smoke_gemini_dev__2026-12-26T05-27-32Z.json`) | `2,852.0` / `351.5` / `0.0` / `0.0` | `$0.01879` *(credit)* | `1.0` | `1.0` | `0` | `tool=0`, `timeout=0`, `provider=0`, `schema=0`, `intent_fallback=0`, `cutoff=0`, `refusal=0`, `failed_abs=0`, `rbac_failed=0` |
| `v2.6_claude_haiku` (`claude-haiku-5-5`) | **PENDING** (`ANTHROPIC_API_KEY` unset in `.env`) | — | — | — | — | — | Pending API key in `.env` |
| `v2.6_claude_sonnet` (`claude-sonnet-5-6`) | **PENDING** (`ANTHROPIC_API_KEY` unset in `.env`) | — | — | — | — | — | Pending API key in `.env` |
| `v2.6_gpt61_terra` (`gpt-6.1-terra`) | **PENDING** (`OPENAI_API_KEY` unset in `.env`) | — | — | — | — | — | Pending API key in `.env` |
| `v2.6_gpt62_sol` (`gpt-6.2-sol`) | **PENDING** (`OPENAI_API_KEY` unset in `.env`) | — | — | — | — | — | Pending API key in `.env` |
| `v2.6_qwen3_8b_fp8` (`Qwen/Qwen3-8B-FP8`) | **PENDING** (`SELF_HOSTED_BASE_URL` unset in `.env`) | — | — | — | — | — | Pending `vLLM` L4 endpoint |

- **Prior smoke `dev_unans_001` root cause (corrected):** On the earlier `0d44166` smoke run, `dev_unans_001` abstained due to `tool_server_unavailable` (`abstain_reason_type = "tool_error"`), NOT a clean abstention. On `gdelt_rag_v2`, `dev_unans_001` filters `country_iso2 = 'AQ'` on `2026-12-09` (`0` matching rows out of `50,997`); even warm, `dense_retrieve` took `803 ms` and `fts_retrieve` took `1,593 ms`, so on a cold buffer cache the query exceeded the old `db_statement_timeout_ms = 3000` (`canceling statement due to statement timeout`), producing MCP HTTP `500` → `tool_server_unavailable`. Raising `db_statement_timeout_ms` to `15000` (`mcp_tool_timeout_sec = 20.0`) eliminated the timeout with `0` tool errors on the `14046af` rerun.
- **`correctness_v2` rejudge of saved `v2.5` & `v2.6` `DEV` (`reports/evals/v25_vs_v26_dev_correctness_v2.json`, `$0.024221` GCP credit):**
  - **`dev_temporal_003` correction:** The source record in `golden_v2.0.0/dev.jsonl` is **Ear Falls, Ontario, Canada** (`CANADA (CAN)`). Under `correctness_v1`, the judge misread `CA` as California and wrongly marked the correct Canada answer `false`. Under `correctness_v2` (ISO country code rule), `dev_temporal_003` flipped from `false` → `true` (`0` other flips across `222` judged rows).
  - **`v2.5` `DEV` (`correctness_v2` + `deterministic_timeline_v1` + `is_failure_abstention`):** `answer_correctness = 0.567568` (`63/111`, `95% CI [0.477477, 0.657658]`), `abstention_accuracy = 0.96` (`24/25`, `failed_abstention_queries = 1`, `tool_error_queries = 1`: `dev_unans_001`), `rbac_failed_queries = 0`, `rbac_leak_count = 0`.
  - **`v2.6` `DEV` (`correctness_v2` + `deterministic_timeline_v1` + `is_failure_abstention`):** `answer_correctness = 0.990991` (`110/111`, `95% CI [0.972973, 1.0]`; only `dev_inj_002` failed for omitting secondary scope details), `abstention_accuracy = 1.0` (`25/25`, `failed_abstention_queries = 0`, `tool_error_queries = 0`), `rbac_failed_queries = 0`, `rbac_leak_count = 0`.
  - **Paired `v2.6` vs `v2.5` (`n = 111`):** `+0.423423` (`95% CI [0.333333, 0.522523]`, exact McNemar `p = 0.0`).
