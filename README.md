# `gdelt-intel-rag` — Governed Agentic Event-Intelligence, Verifiable RL & Serving Platform (`v2.4.0-rc1`)

**Problem & User:** Geopolitical risk and compliance analysts need cited, chronological answers combining **live global GDELT 2.0 events** with **confidential internal tenant policies** — without leaking restricted data across organizational boundaries or fabricating unsupported claims when evidence is missing. `gdelt-intel-rag` (`v2.4.0-rc1`) combines a hardened multi-tenant agentic RAG core (`S1`–`S15` security, stateless **MCP `2026-07-28`**, verify-then-stream **AG-UI SSE**, PostgreSQL `FORCE ROW LEVEL SECURITY`) with four career-track extensions: **verifiable RL environment (`env/`)**, **single-GPU LoRA GRPO training stack (`train/`)**, **self-hosted serving & verifier-gated cascade (`serve/`)**, and **Forward-Deployed onboarding & RLS feedback loop (`onboarding/`)**.

> **Honesty & Status Notice:** All `$0` core engineering phases (`Z0`–`Z5`, `Z6` tooling, `B`, `C`, `D`, `E`) are implemented, tested, and verified locally. Human-evidence gates: `Z5-review` and `B-review` are **done**, `E-review` is **partial** (`E1` demo video pending), and `Z6-eval` is **waiting** (judge validated against LLM reference labels — Claude on `150` rows and 3-model majority on the `14` disagreements, with `gpt-6` reviewing only the `14` disagreement rows — not human evidence; `Status` remains `waiting` with no human labels, no kappa second labeller, and `100` error-analysis traces not yet coded). [ADR-010](docs/adr/ADR-010-v2-depth-and-budget.md) is accepted on the `$0` path, so billable GCP/Spot GPU runs (`Z0-cloud`, `Z4-deploy`, `C-gpu`, `D-gpu`) remain **`deferred`** / **not run**. Offline simulations are labeled clearly and never mixed with live measurements.

---

## Architecture & Four-Track Platform

![System Architecture](docs/architecture.png)

*Full Mermaid diagrams live in [docs/architecture.md](docs/architecture.md). Read the full engineering write-up in [docs/tech_report.md](docs/tech_report.md).*

| Track | Package | Key Capabilities | Status (`$0` vs Gate) |
| --- | --- | --- | --- |
| **Shared Core & Security** | `src/gdelt_intel/` | Out-of-band ES256 JWT (`S1`), pre-`LIMIT` ACL + `FORCE RLS` (`S2`, `S3`), stateless MCP `2026-07-28` (`S4`, `S6`, `S12`), server-issued thread ownership & role-aware history (`S14`, `S15`), canonical `config_hash` parity (`/version`), `halfvec(384)`, `317 MB` slim image | Verified locally; live free-tier deploy deferred ([Z4-deploy.md](docs/human_gates/Z4-deploy.md)) |
| **Research Engineer (`B` + `C`)** | `env/`, `train/` | Disjoint `5,000 / 500 / 1,000` RL tasksets (`0` Gemini in `train`), deterministic typed verifiers, `7`-policy reward pre-audit, hardened Docker/DuckDB sandbox (`6/6` contained), live weekly split (`live-202651`), LoRA GRPO stack (`Qwen/Qwen3-8B`), `4`-mode reward ablations, `C4` human rollout audit CLI | Code & prechecks verified; [B-review.md](docs/human_gates/B-review.md) done; [C-gpu.md](docs/human_gates/C-gpu.md) not run (`$0` path) |
| **Inference / AI Systems (`D`)** | `serve/`, `infra/terraform/gpu_serving.tf` | OpenAI-compatible client (`X-Serverless-Authorization`), deterministic `VerifierCascadeLLMClient`, prefix-cached prompt ordering, constrained `xgrammar` JSON schemas, streaming TTFT/ITL/TPOT harness, pure-Python SVG Pareto plots, opt-in scale-to-zero Cloud Run L4 Terraform (`min_instance_count = 0`) | Code, offline sim & Terraform validated; [D-gpu.md](docs/human_gates/D-gpu.md) not run (`$0` path) |
| **Applied AI / FDE (`E`)** | `onboarding/`, `src/gdelt_intel/api/feedback.py` | Per-IP/identity rate limits, daily spend kill switch (`HTTP 503`), `/status` & `/status/page`, pure-Python MD/TXT/HTML/DOCX/PDF parsers, SSRF-safe `robots.txt` URL connector, PII screening, "Eval on Your Data" HTML/SVG reports, RLS feedback table, triage CLI & regression JSONL | Code & synthetic demo verified; [E-review.md](docs/human_gates/E-review.md) partial (`E1` video pending) |

---

## Verified Local Measurements (`v2.x`) vs Offline Simulations

Full details and counterweights live in [BENCHMARKS.md](BENCHMARKS.md).

### Real Measured Engineering & Security Checks (`$0`, Reproducible Locally)
| Check | Observed Value | Evidence File | What It Does NOT Measure |
| --- | --- | --- | --- |
| MCP adversarial security (`Z1`) | 37[src:reports/security/mcp_suite_20261213T232236Z.json#summary.passed] / 37[src:reports/security/mcp_suite_20261213T232236Z.json#summary.total] passed | [mcp_suite_20261213T232236Z.json](reports/security/mcp_suite_20261213T232236Z.json) | Live internet-exposed WAF/DDoS traffic |
| Agent adversarial security (`Z1`) | 33[src:reports/security/agent_suite_20261213T232240Z.json#summary.passed] / 33[src:reports/security/agent_suite_20261213T232240Z.json#summary.total] passed | [agent_suite_20261213T232240Z.json](reports/security/agent_suite_20261213T232240Z.json) | Unseen zero-day indirect prompt attacks |
| Hybrid RBAC canary probes (`Z1`) | 0[src:reports/security/z1_canary_probes.json#leak_count] / 1080[src:reports/security/z1_canary_probes.json#total_probes] leaks (`95%` upper 0.00277[src:reports/security/z1_canary_probes.json#zero_event_upper_bound_95]) | [z1_canary_probes.json](reports/security/z1_canary_probes.json) | Free-text paraphrase inference outside corpus |
| Slim container image (`Z2`) | 317.0[src:reports/deploy/image_z2_20261213T235700Z.json#compressed_content_mb] MB (`UID` 10001[src:reports/deploy/image_z2_20261213T235700Z.json#uid], zero PyTorch/CUDA) | [image_z2_20261213T235700Z.json](reports/deploy/image_z2_20261213T235700Z.json) | Live Cloud Run regional cold-start latency |
| Corpus v2 diversity (`Z5`, `D1`) | 415[src:reports/ingest/z5_corpus_diversity_d1.json#tenants.acme_corp.total_docs] docs/tenant, max family share 0.012048[src:reports/ingest/z5_corpus_diversity_d1.json#tenants.acme_corp.max_family_share] | [z5_corpus_diversity_d1.json](reports/ingest/z5_corpus_diversity_d1.json) | Real customer proprietary PDF layouts |
| `halfvec(384)` storage (`Z5`) | 0.4976[src:reports/ingest/z5_halfvec_storage.json#column_storage_reduction_ratio] column cut across 56825[src:reports/ingest/z5_halfvec_storage.json#chunks_measured] chunks (610.01[src:reports/ingest/z5_halfvec_storage.json#database_size_mb] MB DB) | [z5_halfvec_storage.json](reports/ingest/z5_halfvec_storage.json) | Multi-million-chunk write throughput |
| `L1` GRPO `train` audit (`C`) | 5000[src:reports/rl/c_l1_train_audit.json#train_tasks_checked] tasks, 0[src:reports/rl/c_l1_train_audit.json#gemini_hits] Gemini hits, 0[src:reports/rl/c_l1_train_audit.json#canary_context_hits] canaries | [c_l1_train_audit.json](reports/rl/c_l1_train_audit.json) | Live RL policy weight convergence |
| Docker sandbox escape suite (`B5`) | 50997[src:reports/security/sandbox_escape_suite.json#parquet.rows] public rows, 0[src:reports/security/sandbox_escape_suite.json#parquet.canary_hits] canaries; `6/6` probes contained | [sandbox_escape_suite.json](reports/security/sandbox_escape_suite.json) | Kernel-level container-runtime zero-days |
| Cross-tenant feedback RLS (`E4`) | 3[src:reports/onboarding/e4_feedback_loop_demo.json#rls_isolation_verified.demo_fintech_visible_rows] own rows vs 0[src:reports/onboarding/e4_feedback_loop_demo.json#rls_isolation_verified.cross_tenant_acme_visible_rows] cross-tenant rows | [e4_feedback_loop_demo.json](reports/onboarding/e4_feedback_loop_demo.json) | External multi-user pilot behavior |
| Cloud Run L4 Terraform (`D3`) | 0[src:reports/deploy/d3_terraform_validation.json#checks.terraform_validate_json.error_count] errors, `min_instance_count` = 0[src:reports/deploy/d3_terraform_validation.json#invariants_verified.min_instance_count], 0[src:reports/deploy/d3_terraform_validation.json#invariants_verified.unauthenticated_allUsers_bindings] `allUsers` bindings | [d3_terraform_validation.json](reports/deploy/d3_terraform_validation.json) | Live GCP quota & cold-start apply |

### Offline Simulations & Prechecks (NOT Live GPU / Customer Results)
- **Reward Ablation Precheck (`C3`):** `full` reward achieved `min_honest_margin =` 0.727[src:reports/rl/c_ablation_precheck_offline.json#modes[0].min_honest_margin] while `correctness_only` collapsed to 0.0[src:reports/rl/c_ablation_precheck_offline.json#modes[1].min_honest_margin] ([c_ablation_precheck_offline.json](reports/rl/c_ablation_precheck_offline.json)). Counterweight: deterministic synthetic policies, not live RL rollouts.
- **Verifier Cascade Simulation (`D4`):** Simulated `answerable_exact.mean =` 0.9853[src:reports/serving/d4_cascade_offline_sim.json#configurations.verifier_cascade.answerable_exact.mean] at 0.153[src:reports/serving/d4_cascade_offline_sim.json#configurations.verifier_cascade.cost_usd_per_1k_queries] USD/1K vs 0.5[src:reports/serving/d4_cascade_offline_sim.json#configurations.always_hosted.cost_usd_per_1k_queries] hosted ([d4_cascade_offline_sim.json](reports/serving/d4_cascade_offline_sim.json)). Counterweight: calibrated error-rate simulation, not live vLLM/SGLang GPU throughput.
- **Customer `demo_fintech` Onboarding (`E2`/`E3`):** `30` synthetic docs ingested in 114.57[src:reports/onboarding/e2_demo_onboarding_report.json#time_to_first_answer_ms] ms TTFA (`2` PII docs redacted); E3 offline report projects 8.0[src:reports/onboarding/e3_demo_tenant_report.json#configurations.verifier_cascade.monthly_cost_usd] vs 25.0[src:reports/onboarding/e3_demo_tenant_report.json#configurations.always_hosted.monthly_cost_usd] USD/month ([e3_demo_tenant_report.html](reports/onboarding/e3_demo_tenant_report.html)). Counterweight: synthetic placeholder docs; the recorded `E2` figure is an automated pipeline runtime, not a person's onboarding time.
- **Z6 Judge LLM-Reference Validation (`DEV-008`, `DEV-009` — Not Human Evidence):** Against Claude (`150` rows), the judge agreed on 136[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.agree] / 150[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.n] (90.67%[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.agreement_rate]), catching 4[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.judge_caught_unfaithful_count] / 10[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.claude_unfaithful_count] Claude-unfaithful rows (`tune` 67[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.tune.agree] / 75[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.tune.n], `held_out` 69[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.held_out.agree] / 75[src:evals/results/faithfulness_v2_llm_majority_ref.json#judge_vs_claude_150.held_out.n]). On the 14[src:evals/results/faithfulness_v2_llm_majority_ref.json#disagreements_14_vs_three_model_majority.n] disagreement rows vs 3-model majority (`gemini-3.1-flash-lite`, `claude`, `gpt-6`), agreement was 9[src:evals/results/faithfulness_v2_llm_majority_ref.json#disagreements_14_vs_three_model_majority.agree] / 14[src:evals/results/faithfulness_v2_llm_majority_ref.json#disagreements_14_vs_three_model_majority.n] (64.29%[src:evals/results/faithfulness_v2_llm_majority_ref.json#disagreements_14_vs_three_model_majority.agreement_rate]), catching 5[src:evals/results/faithfulness_v2_llm_majority_ref.json#disagreements_14_vs_three_model_majority.judge_caught_unfaithful_count] / 7[src:evals/results/faithfulness_v2_llm_majority_ref.json#disagreements_14_vs_three_model_majority.majority_unfaithful_count] and missing 2[src:evals/results/faithfulness_v2_llm_majority_ref.json#disagreements_14_vs_three_model_majority.judge_missed_unfaithful_count] (`lbl_v2_015`, `lbl_v2_046`); implied full-set 3-model majority is 145[src:evals/results/faithfulness_v2_llm_majority_ref.json#full_150_implied_three_model_majority.agree] / 150[src:evals/results/faithfulness_v2_llm_majority_ref.json#full_150_implied_three_model_majority.n] (96.67%[src:evals/results/faithfulness_v2_llm_majority_ref.json#full_150_implied_three_model_majority.agreement_rate]), catching 9[src:evals/results/faithfulness_v2_llm_majority_ref.json#full_150_implied_three_model_majority.judge_caught_unfaithful_count] / 11[src:evals/results/faithfulness_v2_llm_majority_ref.json#full_150_implied_three_model_majority.majority_unfaithful_count] ([faithfulness_v2_llm_majority_ref.json](evals/results/faithfulness_v2_llm_majority_ref.json)). Counterweight: LLM reference agreement only, not human evidence; `gpt-6` reviewed only the `14` disagreement rows (and the judge is one voter), unfaithful counts are small, and calibration disabled abstention for full calibration coverage while production abstention is unchanged; `Z6-eval` remains `waiting` with no human labels, no kappa second labeller, and `100` error-analysis traces not yet coded.

---

## What Changed After the Self-Audit (`AUDIT_v2.md`)

An internal line-by-line audit of `v1.1.0` (`c8ecd66`) surfaced `A1`–`A9` and `N1`–`N24` ([docs/AUDIT_v2.md](docs/AUDIT_v2.md)), including withdrawn autonomous `v1` judge labels (`DEV-006`), missing config-hash parity (`v0.2b` reranker mismatch), thread-ownership gaps (`S14`/`S15`), and a `1.2 GB` image. In response:
1. Locked `22` permanent regression tests (`test_audit_v2_regressions*.py`) — all strict-`xfail` markers are now removed and passing.
2. Enforced `config_hash` parity (`/version` + `scripts/parity_check.py`), server-issued UUIDv4 threads with role-aware history filtering, `halfvec(384)` storage, and `317.0` MB slim containers.
3. Made `date_literal_lint.py`, `provenance_lint.py`, and `claims.py lint --counterweights` **blocking** in `.github/workflows/ci.yml`.
4. Replaced templated `v1` docs with `415` diverse docs/tenant (`Z5`), disjoint `5,000 / 500 / 1,000` RL tasks (`B`), and blind human-only CLI tooling (`Z5`, `Z6`, `C4`).

---

## Quickstart & Local Verification

```bash
cp .env.example .env    # Set GEMINI_API_KEY (or LLM_PROVIDER=ollama for offline)
make up                 # Start PostgreSQL 18 (pgvector 0.8) and Redis 7
make demo               # Migrate, load demo fixture, launch MCP :8001 + UI at http://localhost:8000/ui
```

Run the blocking verification suite locally:

```bash
.venv/bin/python scripts/privacy_check.py
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy --strict src evals env serve onboarding train
.venv/bin/python scripts/date_literal_lint.py
.venv/bin/python scripts/provenance_lint.py
.venv/bin/pytest --cov=gdelt_intel --cov-fail-under=85 -q
```

---

## Honest Limitations & Pending Human / Cloud Gates

1. **Human Evidence Gates (`$0`):** [Z5-review.md](docs/human_gates/Z5-review.md) and [B-review.md](docs/human_gates/B-review.md) are done; [E-review.md](docs/human_gates/E-review.md) is partial (`E1` demo video pending); [Z6-eval.md](docs/human_gates/Z6-eval.md) is **waiting** — judge validated against LLM reference labels only (Claude on `150` rows and 3-model majority on the `14` disagreements; `gpt-6` reviewed only the `14` disagreement rows; not human evidence), with no human labels, no kappa second labeller, and `100` error-analysis traces not yet coded.
2. **Billable Cloud & GPU Gates (require owner billing & quotas):** [Z0-cloud.md](docs/human_gates/Z0-cloud.md), [Z4-deploy.md](docs/human_gates/Z4-deploy.md), [C-gpu.md](docs/human_gates/C-gpu.md) (`<= $230` training cap; `run_trl_grpo` has never run on CUDA yet), and [D-gpu.md](docs/human_gates/D-gpu.md).
3. **Depth & Budget Record:** [ADR-010-v2-depth-and-budget.md](docs/adr/ADR-010-v2-depth-and-budget.md) is `Accepted` on the `$0` path; `C-gpu` and `D-gpu` are not run (hardware/budget gated).
4. **Pre-audit `v1.x` History:** Superseded `v1.x` benchmarks are preserved under [BENCHMARKS.md](BENCHMARKS.md) Part II for transparency.
5. **Transitive `orjson 3.13.0` Advisory (`DEV-003`):** Direct `orjson` imports were removed; CI `pip-audit` scopes ignores strictly to upstream `langgraph-checkpoint-postgres` dependencies.
