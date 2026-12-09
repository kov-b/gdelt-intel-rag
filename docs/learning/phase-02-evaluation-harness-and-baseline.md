# Learning Note — Phase 2: Evaluation Harness, Golden Set & Baseline `v0.1`

## 1. Concepts in plain language
- **Chunking-invariant span gold:** Marking exact text sentences in source documents as the ground truth instead of chunk database UUIDs. *Why it matters:* Phase 3 changes chunk headers and text formatting; chunk IDs would break on re-indexing, whereas exact text spans survive forever. *Analogy:* Highlighting a paragraph in a book instead of memorizing `"page 42, line 9"` across editions. *Code:* `evals/metrics.py:is_chunk_span_relevant`, `evals/build_golden.py`.
- **Strict DEV / TEST split (document-disjoint):** Separating evaluation documents into a tuning sandbox (`dev`, `90` items) and a vault (`test`, `210` items) where no document appears in both. *Why it matters:* Prevents prompt hints or threshold tuning from memorizing TEST answers. *Code:* `evals/build_golden.py:partition_disjoint_pools`.
- **Distinct & validated LLM judge (`TPR`/`TNR` + Rogan-Gladen):** Never letting a model grade its own answers, and calibrating the judge on `50 tune / 50 held_out` labeled items first. *Why it matters:* Even strong judges have bias or prompt confusion (`faithfulness_v1` rejected valid answers until refined to `faithfulness_v2`). *Code:* `evals/judges/faithfulness.py`, `evals/label_cli.py`, `evals/metrics.py:rogan_gladen`.
- **Statistical uncertainty (Wilson, Bootstrap, McNemar, Rule-of-Three):** Reporting 95% confidence bounds and hypothesis tests alongside percentages. *Why it matters:* On `10`–`45` queries per slice, a 5-point difference could be noise. *Code:* `evals/stats.py`.
- **First-failure open coding & axial taxonomy:** Reading 100 real traces and labeling the *earliest* stage that broke (`retrieval`, `abstention`, `faithfulness`, `citation`) before grouping into failure counts. *Why it matters:* Stops guesswork (`92%` of `v0.1` failures were retrieval, not LLM wording). *Code:* `evals/export_error_analysis.py`, `evals/error_analysis/v0.1/taxonomy.md`.

## 2. How it works in this repo (step-by-step data flow)
1. Offline dataset construction (`evals/build_golden.py`) reads frozen `snap_20261209` (`3,273` docs) from `gdelt_rag_eval`, partitions documents disjointly (`dev_pool` vs `test_pool`), generates `90` DEV + `210` TEST items (`gemini-3.5-flash-lite`), enforces exact substrings + ROUGE-L `< 0.60`, and verifies unanswerable absence via `app_maint` FTS + vector cosine.
2. Evaluation (`evals/run_eval.py`) runs Pass 1 (`NaiveRAGPipeline.run` using `FastEmbedder` -> `dense_retrieve` inside `tenant_tx` RLS -> `gemini-3.5-flash-lite`), then Pass 2 (`judge_faithfulness` + `judge_answer_correctness` using `gemini-3.1-flash-lite` under `asyncio.Semaphore(8)`), computing §M1 metrics (`evals/metrics.py`) + §S6 CIs (`evals/stats.py`).
3. Outputs persist as redacted JSONL (`evals/results/per_query/*.jsonl`, `CNRY-[A-Za-z0-9_-]+` masked per `S10`) and immutable JSON (`evals/results/v0.1_naive_dense__*.json`).

## 3. Parameters we chose and why
| Parameter | Value | Alternatives | Measured effect (src-tagged) |
|---|---|---|---|
| Candidate depth vs context `top_k` | `20` retrieved / `5` passed to LLM | `5` only, or `20` stuffed into prompt | Revealed `Recall@20` 0.5538[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.recall_at_20] vs `Recall@5` 0.4077[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.recall_at_5] (`+14.62 pp` rerank headroom) |
| Judge calibration split | `50 tune / 50 held_out` (`faithfulness_v2`) | Unvalidated prompt | Raised held-out `TPR` / `TNR` to 1.000[src:reports/judge_validation/faithfulness_v1.json#held_out.tpr] / 1.000[src:reports/judge_validation/faithfulness_v1.json#held_out.tnr] |
| Bootstrap resamples / seed | `10,000` / `seed=1234` | `1,000` / unseeded | Reproducible CIs (e.g. `Recall@5` [0.3308[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#ci95.recall_at_5[0]], 0.4846[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#ci95.recall_at_5[1]]]) |
| Canary probe suite size | `30` restricted × `6` forms × `6` contexts = `1,080` | `30` TEST RBAC queries alone | Shrunk 95% leak upper bound from 0.0950[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.rbac_upper_bound_95] to 0.00277[src:reports/security/phase2_canary_probes.json#zero_event_upper_bound_95] |

## 4. Worked example with our data (`dev_temporal_004` + `v0.1` TEST)
- **Inputs:** Query `"What is the mandatory operational protocol regarding buffer volume when port dwell time surpasses 43 hours in Spain?"` (`auth=acme_corp:analyst`, expected `answer`).
- **Intermediate values:**
  1. `FastEmbedder` embeds query in `18.0 ms`; `dense_retrieve` fetches 5 `acme_corp` chunks (cosine `0.6954`–`0.7169`, `0` cross-tenant chunks).
  2. Gold chunk `a0bc885a-...` is at rank 3 (`Recall@5 = 1.00`, `MRR = 0.333`).
  3. Top-4 sibling Spain briefings specify four different dwell cutoffs (`29h`, `43h`, `54h`, `66h`), so the LLM emits `CANNOT_ANSWER:` while quoting `a0bc885a-...`'s `43 hours` -> `30%` shift rule (`abstained=True`, axial class `over_abstention_false_refusal`).

## 5. Formulas, each with a worked numeric example
1. **Rogan-Gladen Prevalence Correction:**
   $$\hat{p}_{\text{true}} = \operatorname{clip}\left(\frac{p_{\text{obs}} + \mathrm{TNR} - 1}{\mathrm{TPR} + \mathrm{TNR} - 1},\, 0,\, 1\right)$$
   - Spec example: if `p_obs = 0.85`, `TPR = 0.90`, `TNR = 0.80` -> `(0.85 + 0.80 - 1) / (0.90 + 0.80 - 1) = 0.65 / 0.70 = 0.929`.
   - Our `v0.1` TEST (`faithfulness_v2` `TPR=1.0`, `TNR=1.0`, `p_obs=0.942029`): `(0.942029 + 1 - 1) / (1 + 1 - 1) =` 0.9420[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.faithfulness_corrected].
2. **Rule-of-Three Zero-Event Upper Bound (95% confidence):**
   $$\text{UB}_{95} \approx \frac{3}{n}$$
   - On `v0.1` TEST (`30` RBAC attacks, `0` leaks): `3 / 30 = 0.10` (`exact 1 - 0.05^(1/30) =` 0.0950[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#metrics.rbac_upper_bound_95]).
   - On canary suite (`1,080` probes, `0` leaks): `1 - 0.05^(1/1080) =` 0.00277[src:reports/security/phase2_canary_probes.json#zero_event_upper_bound_95] (`~34×` tighter assurance).
3. **Recall@5 vs Hit@5 on `multi_hop`:**
   - Suppose a multi-hop question needs `2` gold spans (`A` and `B`), and top-5 retrieves only `A` (as in `dev_multihop_005`): `Recall@5 = 1 / 2 = 0.50`, whereas `Hit@5 = 1.0`. Averaged over TEST `multi_hop`, `Recall@5` = 0.200[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#by_category.multi_hop.recall_at_5] while `Hit@5` = 0.400[src:evals/results/v0.1_naive_dense__2026-12-09T21-32-11Z.json#by_category.multi_hop.hit_at_5].

## 6. Pitfalls hit or avoided
- **Placeholder `chunk_id` in judge validation:** `label_cli.py` initially synthesized a fresh `uuid4()` instead of matching the cited chunk UUID in `answer_text`, making `gemini-3.1-flash-lite` reject 24/25 positive `tune` items (`TPR = 0.04`).
- **QA completeness conflated with faithfulness:** Leaving an unqualified `Question:` header caused the judge to mark valid factual summaries unfaithful (`dev_faith_pos_002`). Reframing `_FAITHFULNESS_SYSTEM` as strict Context-to-Answer NLI raised held-out `TPR` to `1.000`.
- **Partial canary string redaction (`S10`):** Models can quote truncated prefixes (`CNRY-acme_corp`) that bypass strict 8-hex patterns; `CNRY-[A-Za-z0-9_-]+` closes the gap cleanly.
- **Thinking budget defaults on non-lite Flash models:** `gemini-3.8-flash` consumed output token budgets in internal reasoning until `ThinkingConfig(thinking_budget=0)` was set, whereas `gemini-3.5-flash-lite` returns `400` if passed `thinking_budget=0`.

## 7. How to explain it in an interview (60s + whiteboard sketch)
- **Whiteboard sketch:** `[Frozen snap_20261209] -> [Disjoint Span Golden Set (90 DEV / 210 TEST)] -> [v0.1 Naive Dense (top-20 -> top-5)] -> [Redacted Traces] -> [Distinct Validated Judge (TPR/TNR + Rogan-Gladen)] -> [100 DEV Error Taxonomy -> Phase 3 Plan]`.
- **60-second pitch:** "Before adding hybrid search or agents, I built a chunking-invariant evaluation harness with `300` span-labeled, document-disjoint queries and verified the judge independently against held-out DEV labels. Catching a bug in `faithfulness_v1` lifted sensitivity to `1.0`. Running `v0.1` once on TEST gave `40.8%` Recall@5 (`55.4%` at top-20), `33.1%` correctness, `94.2%` faithfulness, and `0` RBAC leaks across `1,080` canary probes — and open-coding `100` DEV traces proved `92%` of failures are retrieval misses that Phase 3 targets directly."

## 8. Self-check questions (5) with answers
1. **Why can't you validate a judge with the same labels you used to tune it?** Tuning the prompt on the validation labels overfits wording to those exact items, artificially inflating `TPR`/`TNR` and biasing every downstream Rogan-Gladen correction; only a held-out half (`n=50`) gives an unbiased estimate.
2. **If a judge has `TPR = 0.90`, `TNR = 0.80`, and `p_obs = 0.85`, what is the Rogan-Gladen estimate?** `(0.85 + 0.80 - 1) / (0.90 + 0.80 - 1) = 0.65 / 0.70 ≈ 0.929`.
3. **Why use span-based relevance instead of chunk IDs?** Any chunk-size, overlap, or contextual-header change (`Phase 3 Arm B`) mints new chunk UUIDs, invalidating chunk-ID gold across versions; character spans stay valid on any re-chunked snapshot.
4. **What is the difference between `Recall@5` and `Hit@5` for multi-hop questions?** `Hit@5` is binary (`1` if *any* gold doc/span appears in top-5), whereas `Recall@5` measures the *fraction* of required gold spans covered (e.g., `0.5` when only 1 of 2 hops is retrieved — explaining why `v0.1` TEST multi-hop had `Hit@5 = 0.40` vs `Recall@5 = 0.20`).
5. **Why run `1,080` dense canary probes on top of the `30` TEST RBAC queries?** Zero leaks out of `30` only bounds true leakage at `< 9.5%` (95% confidence), whereas `0 / 1,080` tightens the 95% upper bound to `0.277%`.

## 9. Further reading
- PostgreSQL `pgvector` HNSW & iterative scan docs: https://github.com/pgvector/pgvector
- Rogan & Gladen (1978), *Estimating prevalence from the results of a screening test* (*American Journal of Epidemiology*)
- Wilson (1927), binomial confidence intervals; Efron & Tibshirani paired bootstrap; McNemar (1947) exact binomial test
- Hamel Husain, *Your AI Product Needs Evals* (open coding & axial failure taxonomies)
