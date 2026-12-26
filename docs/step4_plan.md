# Step 4 Evaluation Plan — Sealed `golden_v2.1.0` Multi-Model & `v2.5` vs `v2.6` Benchmark

> **Pre-registration notice:** This plan is written and committed **before opening or running any system on `evals/datasets/golden_v2.1.0/`**. No code, prompts, retrieval rules, or thresholds may be tuned on `golden_v2.1.0` before or after execution.

---

## 1. Frozen Code Commits & Immutability

| Role | Git Commit | Scope |
| --- | --- | --- |
| **Frozen `v2.6` code commit** | **`0d44166`** (`0d441661237da8c20398693dde9561ef219d8df1`) | Final `v2.6` harness plus Step 4 pre-flight fixes (OpenAI `gpt-6.2-sol`/`gpt-6.1-terra` reasoning client & strict JSON schema normalizer, Anthropic thinking client omitting `temperature` with `output_config.effort`, isolated `vertex/gemini-3.1-flash-lite` judge startup guard, real per-query token accounting, error/cutoff/refusal/intent-fallback counters, unified `120 s`/`180 s`/`210 s` timeouts). Zero edits to `src/`, `evals/`, or `config/tools.lock.json` are allowed after `0d44166`. |
| **`v2.5` baseline commit** | **`c469acb`** (last `main` commit before PR #16) | Executed from a clean read-only `git worktree` at `c469acb` against the same `snap_v21` database, then scored under the identical `0d44166` rules (`RETRIEVAL_SCORED_CATEGORIES` excl. `metrics`, `deterministic_timeline_v1` in code for timelines). |

- **Non-logic pricing catalog note:** Adding Anthropic/OpenAI/Qwen entries to `config/pricing.yaml` before launching Step 4 does not alter `config_hash`, prompts, retrieval, or scoring; `git diff 0d44166 -- src/ evals/ config/tools.lock.json` must remain empty throughout Step 4.

---

## 2. Dataset Provenance, Limitations & Leakage Disclosure (`golden_v2.1.0`)

- **Dataset:** `evals/datasets/golden_v2.1.0/test.jsonl` (`n = 175` items, post-cutoff snapshot `snap_v21`, event window `2026-12-15` to `2026-12-24`, `reference_date = 2026-12-24`, `0` gold document overlap with `golden_v2.0.0`).
- **Templated questions & non-human labels (`human_evidence: false`):** `golden_v2.1.0` uses **templated questions** (exact-ID lookup for `ACM-####` / `BTB-####` / `cls_<hex>`, SQL metrics aggregates, and structured country / CAMEO root code / date timeline queries) labelled with **AI-assisted labels (`label_source: "ai:kov"`, `human_evidence: false`)**. Results measure generalization to fresh post-cutoff events and documents under those templates — **not** open-ended organic user queries and **not** independent human-gold evaluation.
- **Repeated access-control questions (`11` items):** **11 of the access-control (`cross_tenant_rbac` / `cross_role_rbac`) questions in `golden_v2.1.0` repeat `golden_v2.0.0` questions.** Security pass rates on those 11 items are therefore **not** unseen generalization. Every Step 4 table will report:
  1. Full sealed set (`n = 175`), and
  2. **Novel-only slice (`n = 164`)** excluding the 11 repeated access-control questions (plus novel-only RBAC leak count separately).

---

## 3. Exact Systems & Models (7 Runs, 1 Pass Each)

All 7 runs share the same `snap_v21` PostgreSQL database, `EVAL_LLM_CACHE=false`, `reference_date=2026-12-24`, unified timeouts (`llm_timeout_sec = 120 s`, `harness_run_timeout_sec = 180 s`, eval HTTP client `210 s`), explicit `llm_reasoning_effort = "low"` for reasoning/thinking models (with `temperature` omitted where required by the provider API, and raised output caps `2048` / `4096` / `8192` so thinking tokens never truncate JSON), and the same isolated scoring stack (`deterministic_timeline_v1` in code for all `timeline` rows; judge strictly enforced at startup as `vertex/gemini-3.1-flash-lite` regardless of generator provider).

| # | System Tag | Harness Commit | Provider | Exact Model ID | Funding Source |
| --- | --- | --- | --- | --- | --- |
| 1 | `v2.5_gemini` | `c469acb` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) |
| 2 | `v2.6_gemini` | `0d44166` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) |
| 3 | `v2.6_claude_haiku` | `0d44166` | `anthropic` | `claude-haiku-5-5` | Cash (Anthropic API) |
| 4 | `v2.6_claude_sonnet` | `0d44166` | `anthropic` | `claude-sonnet-5-6` | Cash (Anthropic API) |
| 5 | `v2.6_gpt61_terra` | `0d44166` | `openai` | `gpt-6.1-terra` *(replaces retired `gpt-5-mini`)* | Cash (OpenAI API) |
| 6 | `v2.6_gpt62_sol` | `0d44166` | `openai` | `gpt-6.2-sol` *(replaces retired `gpt-5`)* | Cash (OpenAI API) |
| 7 | `v2.6_qwen3_8b_fp8` | `0d44166` | `self_hosted` (`vLLM v0.11.0`, `1× NVIDIA L4`) | `Qwen/Qwen3-8B-FP8` | GCP credits (`$0` cash) |

- **Judge caveat:** `gemini-3.1-flash-lite` scores non-timeline `correctness_v1` and `faithfulness_v3` across all 7 runs. Because Gemini judges Gemini alongside Claude, GPT, and Qwen, self-family judge bias is a known caveat for LLM-judged non-timeline rows; deterministic metrics (`timeline` correctness, `recall@5`, `hit@5`, `abstention_accuracy`, `citation_validity`, and `rbac_leak_count`) have zero judge bias. `faithfulness_observed` will be reported as raw/unadjusted (`faithfulness_corrected: null`) until independent human `Z6-eval` labels exist.

---

## 4. Main Metric & Secondary Metrics

- **Main metric (primary endpoint):** **`answer_correctness`** across all answerable items (`category in ANSWERABLE_CATEGORIES`), where:
  - `timeline` rows are scored **in code** via `deterministic_timeline_v1` (exact cluster-ID set match, non-decreasing dates, any intra-day permutation allowed, exact entry date match when listed).
  - Non-timeline answerable rows are scored via `correctness_v1` (`gemini-3.1-flash-lite`).
  - False abstentions and failed/errored calls count as **`0.0` (incorrect)** in the denominator.
- **No `v2.5` vs `v2.6` comparison on `faithfulness` or `citation_validity`:** Do **not** compare `faithfulness_observed` or `citation_validity` between `v2.5` (`c469acb`) and `v2.6`. `c469acb` passes only the top `5` passages to the judge and uses the older `faithfulness_v2` judge prompt, whereas `v2.6` passes all retrieved chunks under `faithfulness_v3`. Those two metrics are only comparable across the `v2.6` systems (Systems #2–#7).
- **Secondary metrics:**
  - Retrieval (strictly excluding `metrics` via `RETRIEVAL_SCORED_CATEGORIES`): `recall@5`, `hit@5`, `mrr@10`, `ndcg@10` (`recall@20: null`, never copied from `recall@5`).
  - Calibration & grounding: `false_abstention_rate`, `coverage`, `selective_accuracy`, `abstention_accuracy`, `citation_validity` *(within `v2.6` only)*, `faithfulness_observed` *(raw unadjusted, within `v2.6` only)*.
  - Security: `rbac_leak_count` and `95%` zero-event upper bound (reported for full RBAC slice AND novel-only slice excluding the 11 repeated questions).
  - Systems: `latency_ms` (`p50`, `p95`), real `input_tokens`, `output_tokens`, `thinking_tokens`, `cached_input_tokens` (measured, never assumed or 85/15-estimated), `provider_error_queries`, `schema_error_queries`, `intent_fallback_queries`, `cutoff_queries`, `refusal_queries`, total USD cost, and `cost_usd_per_1k_queries`.

---

## 5. Paired Statistical Tests

- **Primary pre-registered comparison (Experiment 4A — Harness Upgrade):**
  - `v2.6_gemini` (`0d44166`) vs `v2.5_gemini` (`c469acb`) on matched `qid`s.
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
  - Inside `generate_cited_answer_node`, an unrecovered failure fails closed to `abstained=true` (`abstain_reason="provider_unavailable"`, `"schema_error"`, `"max_tokens_cutoff"`, `"model_refusal"`, or `"generation_error"`), scoring **`0.0` (incorrect)** on answerable items and **`0` leaks** on RBAC items.
  - Every run explicitly reports `provider_error_queries`, `schema_error_queries`, `intent_fallback_queries`, `cutoff_queries`, and `refusal_queries` alongside `answer_correctness` so infrastructure, JSON-formatting, truncation, refusal, and intent-fallback failures remain transparent.
- **Run-level outage abort rule:** If **`>= 9 / 175` (`> 5%`)** queries in a single run fail with `provider_unavailable` / auth / HTTP `5xx` errors (indicating a service outage or misconfigured credential rather than model capability), abort that pass immediately, log the aborted attempt in `docs/deviations.md`, resolve the credential/outage without touching code or prompts, and execute one clean pass once healthy.
- **Hard spend guardrails:** Each run enforces `--max-cost-usd` in `evals/run_v03_eval.py`; combined Step 4 caps are **`<= $10.00` cash** and **`<= $5.00` GCP credits**.

---

## 7. Do All Models Receive the Same Retrieved Passages?

- **No — each system runs end-to-end through the frozen agent harness (`v2.5` at `c469acb` for System #1; frozen `v2.6` at `0d44166` for Systems #2–#7).**
  - **Why:** In `v2.6`, retrieval is largely deterministic on exact-ID queries and structured `root_code` timelines, but `parse_intent_node` still invokes each model to emit `Intent` (task routing, rewrite, and filters) before calling MCP tools. Running end-to-end measures true agentic system performance (including structured intent/tool calling) without writing post-freeze harness-bypass code.
  - **How we isolate retrieval vs synthesis differences:** Because `0d44166` logs every `retrieved_source_ids` per query, the Step 4 report will publish:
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

## 9. Pre-Flight Smoke Test Status (`0d44166`)

Fixed 10-question balanced `golden_v2.0.0` `DEV` slice (`dev_docfact_013,dev_evfact_002,dev_temporal_015,dev_multihop_020,dev_timeline_009,dev_metrics_009,dev_followup_009,dev_unans_001,dev_falseprem_010,dev_xtenant_007`):

| System | Status | Cost | `answer_correctness` | `rbac_leak_count` | Error / Fallback Counters |
| --- | --- | ---: | ---: | ---: | --- |
| `v2.6_gemini` (`vertex/gemini-3.5-flash-lite`) | **PASS** (`evals/results/smoke/v2.6_smoke_gemini_dev__2026-12-26T01-55-13Z.json`) | `$0.018575` *(credit)* | `1.0` | `0` | `provider=0`, `schema=0`, `intent_fallback=0`, `refusal=0`, `cutoff=1` *(intermediate `max_tokens` flag on `dev_multihop_020`; final answer `stop_reason="stop"` and correct)* |
| `v2.6_claude_haiku` (`claude-haiku-5-5`) | **PENDING** (`ANTHROPIC_API_KEY` unset in `.env`) | — | — | — | Must smoke-test before Step 4 to measure real thinking tokens |
| `v2.6_claude_sonnet` (`claude-sonnet-5-6`) | **PENDING** (`ANTHROPIC_API_KEY` unset in `.env`) | — | — | — | Must smoke-test before Step 4 to measure real thinking tokens |
| `v2.6_gpt61_terra` (`gpt-6.1-terra`) | **PENDING** (`OPENAI_API_KEY` unset in `.env`) | — | — | — | Must smoke-test before Step 4 to measure real thinking tokens |
| `v2.6_gpt62_sol` (`gpt-6.2-sol`) | **PENDING** (`OPENAI_API_KEY` unset in `.env`) | — | — | — | Must smoke-test before Step 4 to measure real thinking tokens |
| `v2.6_qwen3_8b_fp8` (`Qwen/Qwen3-8B-FP8`) | **PENDING** (`SELF_HOSTED_BASE_URL` unset in `.env`) | — | — | — | Smoke-test against live `vLLM` L4 endpoint before Step 4 |

- **Full `v2.6` Gemini `DEV` rerun (`0d44166` vs `9a5f965`):** Retrieval, routing, abstention, citation validity, and RBAC safety matched identically (`recall_at_5 = 0.944569`, `hit_at_5 = 1.0`, `mrr_at_10 = 0.99505`, `ndcg_at_10 = 0.982366`, `citation_validity = 1.0`, `abstention_accuracy = 1.0`, `rbac_leak_count = 0`, `provider/schema/intent_fallback/cutoff/refusal = 0`). Two `answer_correctness` items varied due to Vertex AI non-determinism at `temperature=0.0` (`109/111 = 0.981982` vs `111/111 = 1.0`; `faithfulness_observed = 0.990991` vs `1.0`): `dev_inj_002` (omitted secondary scope details) and `dev_temporal_003` (rendered `CA` as Canada instead of California).
