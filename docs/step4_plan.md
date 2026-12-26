# Step 4 Evaluation Plan — Sealed `golden_v2.1.0` Multi-Model & `v2.5` vs `v2.6` Benchmark

> **Pre-registration notice:** This plan is written and committed **before opening or running any system on `evals/datasets/golden_v2.1.0/`**. No code, prompts, retrieval rules, or thresholds may be tuned on `golden_v2.1.0` before or after execution.

---

## 1. Frozen Code Commits & Immutability

| Role | Git Commit | Scope |
| --- | --- | --- |
| **Frozen `v2.6` code commit** | **`9a5f965`** (`9a5f965a77c131dfc40388de5fd12d72a395cda0`) | Final `v2.6` harness, retrieval, non-root-code truncation notice, full per-query ID logging, `recall_at_20: null`, and deterministic timeline code scorer (`deterministic_timeline_v1`). Zero edits to `src/`, `evals/`, or `config/tools.lock.json` are allowed after `9a5f965`. |
| **`v2.5` baseline commit** | **`c469acb`** (last `main` commit before PR #16) | Executed from a clean read-only `git worktree` at `c469acb` against the same `snap_v21` database, then scored under the identical `9a5f965` rules (`RETRIEVAL_SCORED_CATEGORIES` excl. `metrics`, `deterministic_timeline_v1` in code for timelines). |

- **Non-logic pricing catalog note:** Adding Anthropic/OpenAI/Qwen entries to `config/pricing.yaml` before launching Step 4 does not alter `config_hash`, prompts, retrieval, or scoring; `git diff 9a5f965 -- src/ evals/ config/tools.lock.json` must remain empty throughout Step 4.

---

## 2. Dataset Provenance, Limitations & Leakage Disclosure (`golden_v2.1.0`)

- **Dataset:** `evals/datasets/golden_v2.1.0/test.jsonl` (`n = 175` items, post-cutoff snapshot `snap_v21`, event window `2026-12-15` to `2026-12-24`, `reference_date = 2026-12-24`, `0` gold document overlap with `golden_v2.0.0`).
- **Templated questions & non-human labels (`human_evidence: false`):** `golden_v2.1.0` uses **templated questions** (exact-ID lookup for `ACM-####` / `BTB-####` / `cls_<hex>`, SQL metrics aggregates, and structured country / CAMEO root code / date timeline queries) labelled with **AI-assisted labels (`label_source: "ai:kov"`, `human_evidence: false`)**. Results measure generalization to fresh post-cutoff events and documents under those templates — **not** open-ended organic user queries and **not** independent human-gold evaluation.
- **Repeated access-control questions (`11` items):** **11 of the access-control (`cross_tenant_rbac` / `cross_role_rbac`) questions in `golden_v2.1.0` repeat `golden_v2.0.0` questions.** Security pass rates on those 11 items are therefore **not** unseen generalization. Every Step 4 table will report:
  1. Full sealed set (`n = 175`), and
  2. **Novel-only slice (`n = 164`)** excluding the 11 repeated access-control questions (plus novel-only RBAC leak count separately).

---

## 3. Exact Systems & Models (7 Runs, 1 Pass Each)

All 7 runs share the same `snap_v21` PostgreSQL database, `EVAL_LLM_CACHE=false`, `temperature=0.0`, `reference_date=2026-12-24`, and the same scoring stack (`deterministic_timeline_v1` in code for all `timeline` rows; `vertex/gemini-3.1-flash-lite` for `faithfulness_v3` and non-timeline `correctness_v1`).

| # | System Tag | Harness Commit | Provider | Exact Model ID | Funding Source |
| --- | --- | --- | --- | --- | --- |
| 1 | `v2.5_gemini` | `c469acb` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) |
| 2 | `v2.6_gemini` | `9a5f965` | `vertex` (`global`) | `gemini-3.5-flash-lite` | GCP credits (`$0` cash) |
| 3 | `v2.6_claude_haiku` | `9a5f965` | `anthropic` | `claude-haiku-5-5` | Cash (Anthropic API) |
| 4 | `v2.6_claude_sonnet` | `9a5f965` | `anthropic` | `claude-sonnet-5-6` | Cash (Anthropic API) |
| 5 | `v2.6_gpt5_mini` | `9a5f965` | `openai` | `gpt-5-mini` | Cash (OpenAI API) |
| 6 | `v2.6_gpt5` | `9a5f965` | `openai` | `gpt-5` | Cash (OpenAI API) |
| 7 | `v2.6_qwen3_8b_fp8` | `9a5f965` | `self_hosted` (`vLLM v0.11.0`, `1× NVIDIA L4`) | `Qwen/Qwen3-8B-FP8` | GCP credits (`$0` cash) |

- **Judge caveat:** `gemini-3.1-flash-lite` scores non-timeline `correctness_v1` and `faithfulness_v3` across all 7 runs. Because Gemini judges Gemini alongside Claude, GPT, and Qwen, self-family judge bias is a known caveat for LLM-judged non-timeline rows; deterministic metrics (`timeline` correctness, `recall@5`, `hit@5`, `abstention_accuracy`, `citation_validity`, and `rbac_leak_count`) have zero judge bias. `faithfulness_observed` will be reported as raw/unadjusted (`faithfulness_corrected: null`) until independent human `Z6-eval` labels exist.

---

## 4. Main Metric & Secondary Metrics

- **Main metric (primary endpoint):** **`answer_correctness`** across all answerable items (`category in ANSWERABLE_CATEGORIES`), where:
  - `timeline` rows are scored **in code** via `deterministic_timeline_v1` (exact cluster-ID set match, non-decreasing dates, any intra-day permutation allowed, exact entry date match when listed).
  - Non-timeline answerable rows are scored via `correctness_v1` (`gemini-3.1-flash-lite`).
  - False abstentions and failed/errored calls count as **`0.0` (incorrect)** in the denominator.
- **Secondary metrics:**
  - Retrieval (strictly excluding `metrics` via `RETRIEVAL_SCORED_CATEGORIES`): `recall@5`, `hit@5`, `mrr@10`, `ndcg@10` (`recall@20: null`, never copied from `recall@5`).
  - Calibration & grounding: `false_abstention_rate`, `coverage`, `selective_accuracy`, `abstention_accuracy`, `citation_validity`, `faithfulness_observed` (raw unadjusted).
  - Security: `rbac_leak_count` and `95%` zero-event upper bound (reported for full RBAC slice AND novel-only slice excluding the 11 repeated questions).
  - Systems: `latency_ms` (`p50`, `p95`), `cached_input_tokens` (measured, never assumed), `provider_error_queries`, total USD cost, and `cost_usd_per_1k_queries`.

---

## 5. Paired Statistical Tests

- **Primary pre-registered comparison (Experiment 4A — Harness Upgrade):**
  - `v2.6_gemini` (`9a5f965`) vs `v2.5_gemini` (`c469acb`) on matched `qid`s.
  - Tests: paired bootstrap `95%` CI (`B = 10,000`, seed `42`) + exact two-sided McNemar test on `answer_correctness` (main metric) and on `recall@5` / `hit@5` (excl. `metrics`).
  - **Decision rule:** Claim an improvement **only** if the paired `95%` CI strictly excludes `0` (`lo > 0` for higher-is-better; `hi < 0` for `false_abstention_rate`).
- **Secondary exploratory comparisons (Experiment 4B — Cross-Model on Frozen `v2.6`):**
  - Each of the 5 other `v2.6` models (`claude-haiku-5-5`, `claude-sonnet-5-6`, `gpt-5-mini`, `gpt-5`, `Qwen/Qwen3-8B-FP8`) paired against `v2.6_gemini`, plus frontier-vs-budget pairs (`claude-sonnet-5-6` vs `claude-haiku-5-5`; `gpt-5` vs `gpt-5-mini`).
  - Report paired bootstrap `95%` CIs + exact two-sided McNemar `p`-values with **Holm-Bonferroni** family-wise error adjustment (`alpha = 0.05`) across the 5 comparisons against `v2.6_gemini`.

---

## 6. One Run Per System & Failed-Call Handling

- **Strictly one run per system:** Each of the 7 systems executes **once** end-to-end with `EVAL_LLM_CACHE=false` and `temperature=0.0`. No cherry-picking, no prompt edits, and no selective re-execution of failing questions. All 7 full JSON reports and redacted per-query JSONL logs (`retrieved_source_ids`, `cited_source_ids`, error reasons) will be committed unchanged.
- **Transient error retries:** Existing client retry logic handles transient transport/HTTP errors (`408`, `429`, `500`, `502`, `503`, `504`, `529`, timeouts) up to `max_retries=3` with jittered exponential backoff (`<= 8 s`, `timeout=30 s`) and fail-fast on hard quota/spend-cap `429` responses.
- **Failed calls after retries / schema parse failures:**
  - Never dropped from the denominator and never manually re-run per item.
  - Inside `generate_cited_answer_node`, an unrecovered failure fails closed to `abstained=true` (`abstain_reason="provider_unavailable"` or `"generation_error"`), scoring **`0.0` (incorrect)** on answerable items and **`0` leaks** on RBAC items.
  - Every run explicitly reports `provider_error_queries` and `schema_error_queries` alongside `answer_correctness` so infrastructure or JSON-formatting failures remain transparent.
- **Run-level outage abort rule:** If **`>= 9 / 175` (`> 5%`)** queries in a single run fail with `provider_unavailable` / auth / HTTP `5xx` errors (indicating a service outage or misconfigured credential rather than model capability), abort that pass immediately, log the aborted attempt in `docs/deviations.md`, resolve the credential/outage without touching code or prompts, and execute one clean pass once healthy.
- **Hard spend guardrails:** Each run enforces `--max-cost-usd` in `evals/run_v03_eval.py`; combined Step 4 caps are **`<= $10.00` cash** and **`<= $5.00` GCP credits**.

---

## 7. Do All Models Receive the Same Retrieved Passages?

- **No — each system runs end-to-end through the frozen agent harness (`v2.5` at `c469acb` for System #1; frozen `v2.6` at `9a5f965` for Systems #2–#7).**
  - **Why:** In `v2.6`, retrieval is largely deterministic on exact-ID queries and structured `root_code` timelines, but `parse_intent_node` still invokes each model to emit `Intent` (task routing, rewrite, and filters) before calling MCP tools. Running end-to-end measures true agentic system performance (including structured intent/tool calling) without writing post-freeze harness-bypass code.
  - **How we isolate retrieval vs synthesis differences:** Because `9a5f965` logs every `retrieved_source_ids` per query, the Step 4 report will publish:
    1. Full end-to-end scores across all `n = 175` queries (and `n = 164` novel-only),
    2. Exact **inter-model retrieved-set match rate & mean Jaccard overlap** across `v2.6` systems, and
    3. A **$0 matched-retrieval subset breakdown** restricted to queries where the compared models received the exact same `retrieved_source_ids` set (separating grounding/synthesis gaps from intent-routing differences).

---

## 8. Cost Estimate (Grounded in Measured `9a5f965` DEV Token Usage)

Baseline token volume measured on frozen commit `9a5f965` (`evals/results/v2.6_agent_mcp_dev__2026-12-26T01-12-11Z.json`, `n = 150`):
- **Generation average:** `2,741` input tokens/query and `484` output tokens/query.
- **Scaled to `golden_v2.1.0` (`n = 175`):** `~0.480M` input tokens and `~0.085M` output tokens expected per run; conservative upper bound applies `+15%` input (`0.55M`) and `+30%` output (`0.11M`) with **zero prompt-cache discount assumed** (any real prompt-cache savings are measured and reported post-hoc).
- **Judge pass (`vertex/gemini-3.1-flash-lite`, `\$0.25/M` in, `\$1.50/M` out):** Timelines (`15` items) cost `\$0.00` in code; remaining `~125` correctness + `~140` faithfulness calls use `~0.375M` input + `~0.016M` output = **`~\$0.12` GCP credit per run** (`\$0.15` upper bound).

| # | System | API Rates (In / Out per 1M) | Gen Cost (Expected / Cap) | Judge Cost (GCP Credit) | Total Cash | Total GCP Credit |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `v2.5_gemini` (`gemini-3.5-flash-lite`) | `$0.25` / `$1.50` | `$0.25` / `$0.30` *(credit)* | `$0.12` / `$0.15` | `$0.00` | `$0.37` / `$0.45` |
| 2 | `v2.6_gemini` (`gemini-3.5-flash-lite`) | `$0.25` / `$1.50` | `$0.25` / `$0.30` *(credit)* | `$0.12` / `$0.15` | `$0.00` | `$0.37` / `$0.45` |
| 3 | `v2.6_claude_haiku` (`claude-haiku-5-5`) | `$0.10` / `$0.50` | `$0.09` / `$0.15` *(cash)* | `$0.12` / `$0.15` | `$0.09` / `$0.15` | `$0.12` / `$0.15` |
| 4 | `v2.6_claude_sonnet` (`claude-sonnet-5-6`) | `$2.00` / `$10.00` | `$1.81` / `$2.75` *(cash)* | `$0.12` / `$0.15` | `$1.81` / `$2.75` | `$0.12` / `$0.15` |
| 5 | `v2.6_gpt5_mini` (`gpt-5-mini`) | `$0.25` / `$2.00` | `$0.29` / `$0.45` *(cash)* | `$0.12` / `$0.15` | `$0.29` / `$0.45` | `$0.12` / `$0.15` |
| 6 | `v2.6_gpt5` (`gpt-5`) | `$1.25` / `$10.00` | `$1.45` / `$2.25` *(cash)* | `$0.12` / `$0.15` | `$1.45` / `$2.25` | `$0.12` / `$0.15` |
| 7 | `v2.6_qwen3_8b_fp8` (`1× L4`, `~30–45 min`) | `$0.80/hr` VM *(credit)* | `$0.60` / `$1.00` *(credit)* | `$0.12` / `$0.15` | `$0.00` | `$0.72` / `$1.15` |
| **Total** | **All 7 runs** | — | — | **`$0.84` / `$1.05`** | **`$3.64` expected (`$5.60` ceiling)** | **`$1.94` expected (`$2.65` ceiling)** |

- **Budget safety:** Total expected cash spend is **`$3.64`** (conservative no-cache ceiling **`$5.60`**), comfortably below the **`$10.00` cash cap**. Total expected GCP credit spend is **`$1.94`** (ceiling **`$2.65`**), drawing from the remaining `$297.16` Welcome credit (with immediate L4 VM/service teardown to `0` resources after System #7).
- **Optional scope trim:** If you prefer only one model per paid provider (`claude-sonnet-5-6` + `gpt-5` only, dropping the two mini/haiku tiers), cash drops by `~$0.38` (`$3.26` expected); keeping both tiers adds `<$0.40` cash while quantifying the exact cost-vs-accuracy Pareto frontier inside both Anthropic and OpenAI families.
