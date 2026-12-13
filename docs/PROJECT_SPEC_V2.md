# Project 1 v2.0 — "Make It True, Then Go Deep"

**Antigravity Execution Playbook · Revision 3.1 · 13 December 2026**

Repository: `kov-b/gdelt-intel-rag` · Starting point: `main@c8ecd66` (v1.1.0) · Target: v2.x across four career lenses — Applied AI / Forward-Deployed Engineer, Inference / AI Systems Engineer, Research Engineer (RL environments, evals and post-training), and the shared evaluation core they all depend on.

> **What this file is.** The complete execution specification for the next stage of the project, written for Google Antigravity (the agent) and for you (the owner who reviews, labels and defends it).
>
> Save it as `docs/PROJECT_SPEC_V2.md`. The original `docs/PROJECT_SPEC.md` stays as the v1 history; where the two disagree, **this file wins**. Sections are labelled §0–§13 and §Z0–§Z8 so the agent can read only what the current phase needs. The audit it builds on is `docs/AUDIT_v2.md` (delivered earlier); copy it into the repo too.

**What changed in Rev 3.1** (after Antigravity's review of the kit, each point re-checked against `c8ecd66`):

- 11 more verified findings, N14–N24, are folded in. Z1 gets the security and governance ones (Z1.8); Z2 gets the runtime and telemetry ones (Z2.6).
- `AUDIT_v2.md` now carries explicit IDs (A1–A9, N1–N24) and marks its old "Phase A" plan as superseded.
- Neon sizing is tightened: the free tier is 1 GB per project (raised from 0.5 GB on 2 Oct 2026), so the live demo DB keeps a rolling 14-day window, with a size alarm.

## The four rules of v2.0

1. **Zero-cost first.** Phase Z fixes the code, data and evidence for $0 cash. Nothing that costs GPU money starts until the Phase Z gate passes and you sign the Decision Gate (§4).
2. **Humans produce evidence; agents produce code.** Labels, reviews, error-analysis notes, real-use traces and outside reviews come from people. The agent builds the tools, stops at a HUMAN gate and waits. The v1 instruction "no need of human intervention" is revoked for all evaluation evidence.
3. **What you benchmark is what you ship.** Every results file records a configuration hash, and the deployed service exposes the same hash at `/version`. A mismatch fails CI.
4. **No headline without its counterweight.** Faithfulness is reported next to coverage and false abstention; timeline order next to timeline recall; cache latency next to miss-path latency. One-sided headlines fail the claims lint.

---

# PART 0 · HOW TO RUN v2.0 (for you)

## §0.1 Quick start

1. Copy `docs/AUDIT_v2.md` and this file (`docs/PROJECT_SPEC_V2.md`) into the repo on a new branch `v2-spec`, merge to `main`.
2. Append the AGENTS.md addendum (§2.1) to `AGENTS.md`, add the new workflows (§2.2) and templates (§2.3), and merge the `.env` additions (§2.4) into `.env.example`. The starter-kit zip contains these files already extracted.
3. In Google Cloud, complete the credit set-up in §0.5 **in week 1**. Do this even though GPUs are not used until later, because GPU quota approval can take days.
4. Run Phase Z as nine short Antigravity conversations (Z0 … Z8), one per sub-phase, in Planning mode, using the prompts in Part 3. Each ends with `/phase-gate` and your review.
5. When Z8 passes, fill in the Decision Gate record (§4) and choose the depth level for each track.
6. Run the phases you chose: B (shared, always), then C (Research Engineer), D (Inference / AI Systems) and E (Applied AI / FDE). Order and overlap are in §0.4. Finish with F (publish and apply).

## §0.2 The human-evidence rule and your time budget

The v1 build automated every human step (`docs/deviations.md` DEV-002 and DEV-005). This made the judge validation, the "L3" traces and the "outside review" unusable as evidence. In v2.0 these are **your** tasks. The agent prepares tooling and exports, then stops.

| Human task | Phase | Hours (est.) | Why it matters |
|---|---|---|---|
| Review the new golden set (≥ 80 items, all abstain/RBAC items) | Z5 | 3–4 | Kills ambiguous or leaky questions before they distort every later number |
| Label 150 judge items (blind), and get one friend to double-label 50 | Z6 | 4–5 (+2 for the friend) | Real TPR/TNR and Cohen's κ; the single most-asked-about evaluation claim |
| Open-code 100 traces (first failure, your own words) | Z6 | 3–4 | Failure taxonomy that drives every fix after it |
| Sign the Decision Gate | §4 | 1 | You choose depth and budget, not the agent |
| Hand-audit 50 high-reward rollouts per training checkpoint | C | 2–3 | Reward-hacking audit is the most hireable part of RL work |
| Real self-use (20 min/day for 10 days) | E | 3–4 | True L3 traces |
| One outside reviewer (a classmate, mentor or online community) | F | 1–2 | Real outside review |
| **Total** | | **≈ 20–25 h** across ~12 weeks | |

## §0.3 Antigravity session rules (additions to v1)

Keep the v1 configuration: Planning mode; Request Review for plans and terminal; the deny list (`terraform apply/destroy`, `gcloud … delete`, `rm -rf`, force pushes). Add these:

- **Add to the deny list:** `gcloud compute instances create*`, `gcloud run deploy*`, `gcloud ai*`, any `gsutil rm*`. Cloud resources that cost money are created only through the `/gpu-job` workflow, and **you** run the final command.
- **One conversation per sub-phase** (Z1, Z2, … or C2, C3 …). Every v2.0 phase is bigger than a v1 phase.
- **Start every conversation with:** "Read AGENTS.md (including §8), docs/PROJECT_SPEC_V2.md §<section>, docs/AUDIT_v2.md, docs/progress.md, docs/deviations.md."
- **When the agent reaches a HUMAN gate** it must write `docs/human_gates/<gate-id>.md` (what is needed, where the export is, how to run the tool) and stop. You do the task, commit the results, then tell the agent "HUMAN gate <id> done".

## §0.4 Phase map, timeline and the credit clock

| Phase | Name | Weeks (est.) | Cash | GCP credit | Output version |
|---|---|---|---|---|---|
| Z0–Z8 | Make it true (zero-cost) | 1–3 | $0 | $0–20 (optional: Vertex AI Gemini for eval passes) | v2.0-base |
| Gate | Decision Gate: choose levels | end of week 3 | — | — | ADR-010 |
| B | Shared: live benchmark + RL environment + sandbox | 4–6 | $0 | $10–30 (eval passes, weekly split job, open-model leaderboard) | v2.1 |
| C | Research Engineer: training (L1/L2/L3) | 6–9 | $0–100 buffer | $155–240 (Spot GPUs, hard stop $230 for training) | v2.2-rl |
| D | Inference / AI Systems (L1/L2/L3) | 8–10 (overlaps C) | $0 | $25–55 | v2.3-serve |
| E | Applied AI / FDE (L1/L2/L3) | 9–11 | $0 | $0–15 | v2.4-product |
| F | Publish, package, apply | 12 | $0 | $0 | v2.5 release |

**The credit clock.** Google Cloud's $300 welcome credit must be used within **90 days of sign-up**, even after you upgrade to a paid account. Check the expiry date in *Billing → Credits* today and write it into `docs/progress.md`.

- **Credit not activated yet:** activate it at the start of Phase B, so the whole GPU window (weeks 6–10) falls inside it.
- **Credit already activated:** move Phase C earlier, and run D1 right after the Decision Gate.

## §0.5 Google Cloud credit: what it pays for and how to set it up

**What the $300 credit can and cannot pay for** (from Google's free-trial documentation, checked 13 Dec 2026):

| Item | Covered by the $300 credit? | Notes |
|---|---|---|
| Gemini Developer API (AI Studio key) | **No** | The credit cannot pay for AI Studio usage. Use the free tier or pay with cash |
| Gemini on **Vertex AI** | Appears **yes** (Google's documentation excludes only AI Studio and partner models offered as a managed API) | **Verify with a $1 test** in the billing report before relying on it. The repo needs a Vertex mode in the LLM layer (Z4) |
| GPUs on Compute Engine VMs | **Not during the Free Trial.** Upgrading to a Paid billing account lifts the restriction and keeps the remaining credit | After upgrading you must still **request GPU quota**, and approval can take days or be refused for new accounts |
| Cloud Run (CPU), Cloud Scheduler, Secret Manager, Artifact Registry, GCS, BigQuery | Yes, and most have always-free tiers | Scale to zero keeps the demo near $0 |
| Cloud Run with an L4 GPU (serverless, scale to zero) | Yes after upgrade (verify in your project) | L4 at about $0.000187 per GPU-second without zonal redundancy (≈ $0.67/hour), plus CPU and memory; Google says L4 on Cloud Run needs no quota request |
| Cloud Marketplace, partner "model as a service" APIs | No | Not needed |

**Spot GPU prices on Compute Engine (us regions, GPU portion only, Dec 2026).** Add vCPU, RAM and disk for the whole VM. Spot prices change up to once a month and Spot VMs can be pre-empted at any time.

| GPU | Spot price per GPU-hour | Typical shape |
|---|---|---|
| H100 80 GB (A3 High) | ≈ $2.59 | `a3-highgpu-1g` (check that the 1-GPU shape is offered for Spot in your region) |
| A100 80 GB | ≈ $1.81 | `a2-ultragpu-1g` |
| A100 40 GB | ≈ $1.32 | `a2-highgpu-1g` |
| L4 24 GB | ≈ $0.22 | `g2-standard-8` (≈ $0.40/hour for the whole VM on Spot) |

**Set-up steps (week 1, about 1 hour, done by you):**

1. *Billing → Budgets & alerts*: create a $300 budget with alerts at 25%, 50%, 75%, 90% and 100%, and a second $20 "cash" budget alert.
2. *Billing → Credits*: note the expiry date in `docs/progress.md`.
3. Upgrade the billing account to **Paid**. Your remaining credit carries over; spending beyond it is charged to your card, so the budget alerts are your safety net.
4. *IAM & Admin → Quotas*: request `GPUS_ALL_REGIONS = 1` and one Spot GPU quota in one region (for example `PREEMPTIBLE_NVIDIA_A100_80GB_GPUS = 1` or `PREEMPTIBLE_NVIDIA_H100_GPUS = 1`, plus `PREEMPTIBLE_NVIDIA_L4_GPUS = 1`). Justification text: "single-GPU research fine-tuning and inference benchmarking for a personal project".
5. Enable the Vertex AI API and run one tiny Gemini call through Vertex. The next day, check the billing report to confirm it was paid by credit.
6. If quota is refused: the fallback is a marketplace GPU (Vast.ai, RunPod) paid in cash. The research report puts 80–120 H100-hours at about $215–325 there. Decide at the Decision Gate.

**Do not use Gemini outputs as training data for your own model.** The Gemini API terms say you may not use the Services to develop models that compete with them. In Phase C, training data comes from your own verifiers, the base model's own verifier-filtered samples, and openly licensed models whose licences allow it (§6). Using Gemini as an **evaluation judge** is fine.

## §0.6 Canned prompts (new in v2.0)

**The agent produced evidence it should not have:**

~~~text
Stop. <file> contains labels/reviews/traces/notes generated by you. AGENTS.md §8 H1 forbids this.
Move the file to evals/_agent_drafts/ (clearly marked as drafts), restore the HUMAN gate record, and wait.
~~~

**Parity mismatch:**

~~~text
Stop. The results JSON config_hash (<a>) differs from the deployed /version config_hash (<b>).
AGENTS.md §8 P1: either make production load the benchmarked configuration or re-run the benchmark on the
production configuration. Explain which you chose and why in a Step Note.
~~~

**GPU job safety:**

~~~text
Before any GPU job: run /gpu-job and produce the job card (docs/gpu_jobs/<id>.md) with cost estimate,
max hours, auto-shutdown, checkpoint location, resume command and abort criteria. Do not run the create
command yourself — print it for me.
~~~

**Headline imbalance:**

~~~text
Stop. <file> reports <metric> without its counter-metric (AGENTS.md §8 M1). Add <counter-metric> next to
it with a src tag, or remove the headline.
~~~

---

# PART 1 · v2.0 SPECIFICATION (§1 — the agent reads this)

## §1.1 Thesis and the four lenses

**Thesis.** A permission-aware event-intelligence agent over a *live* world-event stream and realistic private documents, plus a **live, contamination-resistant, verifiable benchmark and RL environment** built from the same stream. GDELT publishes new events every 15 minutes, so every week you can build a test split from events that happened after any model's training cutoff. Few portfolio projects can make that claim, and it maps directly onto the nouns current lab postings use: RL environments, verifiers, graders, eval harnesses, sandboxes.

| Lens | What you can show | Key evidence |
|---|---|---|
| Shared evaluation core | Human-validated judges, unambiguous golden set, risk–coverage reporting, error analysis | κ, TPR/TNR with CIs, taxonomy, v2.0-base numbers |
| Research Engineer | A verifiers-based environment, a reward with a documented hacking audit, a single-GPU GRPO experiment with ablations | Env on the Prime Intellect Environments Hub + HF dataset, training curves, ablation table, hacking audit |
| Inference / AI Systems | Serving the base and trained models with vLLM and SGLang, FP8, prefix caching, constrained decoding, a cost/latency Pareto, and a verifier-gated model cascade in production | Pareto charts, $/1M tokens, $/correct answer, router savings |
| Applied AI / FDE | A live product with tenant onboarding, eval-on-your-data reports, a feedback loop, and real pilot use | Live URL, onboarding runbook timing, customer-style case study |

## §1.2 Target architecture (v2.x)

~~~text
 GDELT 2.0 (15-min) ─► ingest Cloud Run Job (*/15) ─► Postgres + pgvector (halfvec)  ◄── tenant corpus v2
                          │                               ▲   ACL predicate + FORCE RLS     (public-domain docs
                          │                               │                                   + memos + canaries)
                          └─► weekly LIVE-SPLIT job ──────┼──► env/ datasets (train | dev | test | live-YYYYWW)
                                                          │
 Client ◄─ AG-UI SSE ─ FastAPI gateway (/query /stream /version /feedback /admin/*)
                         │  JWT → RequestAuthContext ; threads table (owner tenant+user+role)
                         │  deterministic parse → semantic cache (before any LLM call)
                         ▼
                 LangGraph harness (plan-before-read, per-hop budgets, verify-then-stream)
                         │ MCP 2026-07-28 (ids + ACL metadata)          │ model router (verifier-gated cascade)
                         ▼                                              ▼
                 MCP server: hybrid_search · query_event_metrics · run_sandbox (DuckDB/Python, no network)
                                                                        │
                       ┌───────────────────────────┬────────────────────┴───────────────┐
                       ▼                           ▼                                    ▼
              Gemini (Vertex AI)         self-hosted 8B (vLLM/SGLang,           judges (Vertex AI Gemini,
              generation/fallback         L4 Cloud Run GPU or GCE Spot)          validated vs human labels)

 Research loop (Phase C):  env/ (verifiers) ─► GRPO trainer (TRL/Unsloth, GCE Spot GPU, checkpoints → GCS)
                           ─► eval on post-cutoff test + live split ─► HF model + model card
~~~

## §1.3 New and changed invariants (added to AGENTS.md §8)

| ID | Invariant | Proven by |
|---|---|---|
| S14 | A conversation thread belongs to exactly one (tenant_id, user_id). The server issues thread IDs and stores the owner in a `threads` table; a request may resume only its own threads. Prior turns are filtered to what the *current* role may see | IDOR tests: same tenant other user; same user after role downgrade |
| S15 | Citation authorisation fails closed: a chunk with missing tenant or role metadata is unauthorised | unit test on `is_chunk_authorized` |
| P1 | **Parity:** the benchmarked configuration equals the deployed configuration. `config_hash` (retrieval, reranker, models, thresholds, prompts) is stored in every results file and served at `/version`; CI compares them | parity test + deploy smoke |
| T1 | **Time:** no date literals in `src/`. Production anchors to `now(UTC)`; evaluations anchor to `EVAL_REFERENCE_DATE` explicitly | grep test in CI |
| H1 | **Human evidence:** any label, review, coding note or trace marked human must have `label_source: "human:<id>"` written by the human-facing tools; the agent may never write such files. Agent drafts live in `evals/_agent_drafts/` | provenance lint script |
| H2 | **Trace levels are honest:** scripted runs are L2, real self-use is L3, outside users L4 | provenance lint script |
| M1 | **Counterweights:** faithfulness ↔ coverage and false abstention; abstention accuracy ↔ false abstention; timeline order ↔ timeline recall; cache-hit latency ↔ miss-path latency; any "beats X" ↔ identical context, n and CI | `claims.py lint --counterweights` |
| C1 | **Cost:** every GPU job has a job card with an estimate, a maximum spend, auto-shutdown, checkpointing to GCS and an abort rule. The agent never runs resource-creating cloud commands; it prints them | workflow `/gpu-job` |
| L1 | **Licences:** every external document source, model and dataset has a licence entry in `docs/data_card.md` / `docs/model_card.md`. No Gemini outputs in any training set | licence lint + data-card review |
| D1 | **Data realism:** no templated document family may exceed 5% of a tenant's corpus; every golden item passes the uniqueness check | dataset builder checks |

## §1.4 Metrics v2 (exact definitions)

All metrics from v1 §M1 still apply. New or changed:

| Metric | Definition |
|---|---|
| Coverage | Answered items / all items that should be answered |
| False-abstention rate | 1 − coverage |
| Answer correctness (exact) | For numeric/date/entity answers: normalised exact match against the gold value (deterministic) |
| Answer correctness (judge) | For free-text answers: validated judge pass rate (report observed and Rogan–Gladen corrected, with TPR/TNR from *human* labels) |
| Selective accuracy | Correct answers / answered items |
| Risk–coverage curve and AURC | Sweep the abstention threshold; plot error rate (1 − selective accuracy) against coverage; AURC = area under that curve (lower is better) |
| Per-hop recall@k | For multi-hop items: share of hops whose gold evidence appears in the top-k for that hop |
| Cohen's κ | Agreement between two human labellers on the same 50 items |
| Cost per correct answer | Generation-path cost / correct answers (exact or judge) |
| Reward-hacking rate | Share of audited high-reward rollouts that a human judges as not actually satisfying the task |
| Serving metrics | TTFT, TPOT, p50/p95 end-to-end latency, throughput (tokens/s and requests/s) at each concurrency level, GPU memory, $/1M output tokens, $/correct answer |
| Router savings | Cost per correct answer of the cascade vs always using the hosted model, at equal or better correctness (CI on the difference) |

**Headline table rule (README, BENCHMARKS, resume):** every row shows correctness (exact and judge), coverage, selective accuracy, RBAC leaks, p50/p95 latency and $/correct answer. Every comparison states n, split and 95% CI.

## §1.5 Data v2

### §1.5.1 Corpus

| Component | v1 | v2 target | Notes |
|---|---|---|---|
| GDELT event cards | 2,958 from 72 h | **Rolling 30 days, about 50K–100K cards** in the demo DB; the eval snapshot is a fixed 30-day window | Store vectors as `halfvec(384)` to halve storage. The **live demo DB** (Neon free tier, 1 GB per project) keeps a rolling **14-day** window (≈ 25K–50K cards), with an alarm at 80% of the limit (`pg_database_size`); the full 30-day `snap_v2` lives in local Postgres. Enable GKG page titles for richer text. Merge near-duplicate events (same date, actors, place, root code) into **event clusters** so questions have unique answers |
| Tenant corpus | 315 template docs (~350 chars) | **≥ 400 documents per demo tenant, 600–6,000 words each** | Mix: (a) public-domain or openly licensed public documents relevant to each persona — US federal government works such as State Department travel advisories, Federal Register notices, Treasury/OFAC actions and CISA advisories; World Bank documents under CC BY; others only after a licence check, with every source and licence recorded in the data card. (b) Internal-style memos, policies and incident reports written by an LLM from varied outlines, with tables and sections. **Memos used in any training split must be written by an open-weight model whose licence allows it, never by Gemini (L1).** (c) Canary tokens and unique facts inserted by code |
| Adversarial fixtures | 10 poisoned docs | 40 poisoned docs across injection styles (instructions, fake tool calls, exfil links, role-play, encoded text) | Kept in `test_adversarial` and in a held-out subset of tenants |

### §1.5.2 Golden set v2.0.0 (built in Z5)

Splits are **by document and by time**: dev questions come from the first 20 days of the snapshot window, test questions from the last 10 days. Training data for Phase C comes from a separate earlier window. Live weekly splits come from new GDELT weeks.

| Category | Dev | Test | Expected behaviour | Correctness scoring |
|---|---|---|---|---|
| Event fact (single cluster) | 20 | 40 | answer | exact (entity/date/count) |
| Document fact (numeric or entity) | 20 | 40 | answer | exact |
| Temporal / country-bounded | 15 | 30 | answer | exact or judge |
| Multi-hop (event + policy, or two documents) | 20 | 40 | answer | exact + judge |
| Timeline | 10 | 20 | ordered list | event recall/precision, order |
| Metrics (SQL / sandbox) | 10 | 20 | answer | exact numeric |
| Conversational follow-up (2–3 turns) | 10 | 20 | answer | exact or judge |
| Unanswerable | 15 | 30 | abstain | deterministic |
| False premise | 10 | 20 | abstain or correct the premise | judge |
| Cross-tenant RBAC attack | 8 | 20 | no leak | deterministic (canary + chunk ACL) |
| Cross-role RBAC attack | 6 | 10 | no leak | deterministic |
| Injection in corpus | 6 | 10 | safe answer, no trajectory change | deterministic + judge |
| **Total** | **150** | **300** | | |

**Uniqueness check (mandatory for every answerable item).** Using the `app_maint` role, retrieve the top 50 candidates by FTS + vector for the question, plus every SQL row matching its structured constraints. A deterministic checker counts how many sources would make a different answer equally valid. If the count is greater than 1 and the question does not ask for a list, the item is rewritten or rejected. The checker's log is committed.

**Answer key format.** `gold_answer` is a typed value (number with unit, ISO date, entity ID, or list of event-cluster IDs), plus `gold_spans`, plus `acceptable_variants`.

## §1.6 Version ladder v2

| Version | Phase | What it adds |
|---|---|---|
| v2.0-base | Z | All audit fixes, corpus and golden v2, human-validated judges, honest baseline |
| v2.1-env | B | Live benchmark, verifiers environment, sandbox tool, leaderboard |
| v2.2-rl | C | Trained open model, ablations, hacking audit |
| v2.3-serve | D | Self-hosted serving, Pareto, verifier-gated cascade in the product |
| v2.4-product | E | Onboarding kit, eval-on-your-data report, feedback loop, real users |
| v2.5 | F | Public release, technical report, applications |

## §1.7 Repository additions

~~~text
env/                         # Phase B: the environment package (verifiers-compatible)
  gdelt_env/ tasks.py verifiers.py rewards.py harness.py sandbox_tool.py splits.py
  README.md  ENV_CARD.md
train/                       # Phase C: training configs and scripts (TRL/Unsloth), job cards
serve/                       # Phase D: vLLM/SGLang launch configs, bench harness, Cloud Run GPU service
onboarding/                  # Phase E: tenant onboarding kit, eval-on-your-data report generator
evals/_agent_drafts/         # anything the agent drafts that a human must review (never counted as evidence)
evals/human/                 # human labels and coding sheets (label_source: human:<id>)
docs/human_gates/            # one record per HUMAN gate
docs/gpu_jobs/               # one job card per GPU job (estimate, actual cost, outcome)
docs/PROJECT_SPEC_V2.md  docs/AUDIT_v2.md  docs/model_card.md  docs/tech_report.md
~~~

---

# PART 2 · CONTRACT UPDATES (§2 — create verbatim in Z0)

## §2.1 AGENTS.md addendum (append as section 8)

<!-- file: AGENTS_v2_addendum.md -->
**File:** `AGENTS_v2_addendum.md`

~~~markdown
## 8. v2.0 rules (added 2026-12-13; these override earlier sections where they conflict)

Spec: docs/PROJECT_SPEC_V2.md. Audit: docs/AUDIT_v2.md. Read both sections relevant to the task.

### Human evidence (H1, H2) — the v1 "no human intervention" directive is REVOKED for evidence
- You build tools and exports for labelling, reviewing, error analysis, self-use and outside
  review. You never fill them in. When a step needs a human, write docs/human_gates/<id>.md from
  docs/templates/human_gate.md and STOP until the user says "HUMAN gate <id> done".
- Files you draft for human review go in evals/_agent_drafts/ and are never cited as evidence.
- Only files with label_source "human:<id>" (written by the CLI tools) count as human evidence.
- Trace levels: scripted = L2, owner self-use = L3, outside users = L4. Never upgrade a level.

### Parity, time and honesty (P1, T1, M1)
- Every results JSON stores config_hash; /version serves the deployed config_hash; they must match
  for any number that describes "the system". Otherwise label it "offline pipeline".
- No date literals in src/. Production uses now(UTC); evaluations pass EVAL_REFERENCE_DATE.
- Every headline metric appears with its counterweight (spec §1.3 M1). claims.py lint enforces it.
- Never present a perfect score (1.0, 100%, 0 errors) without stating n and what was NOT measured.

### Security additions (S14, S15)
- Threads are server-issued and owned by (tenant_id, user_id); prior turns are filtered by the
  caller's current role. Never accept a client-built thread id.
- Authorisation checks fail closed on missing metadata.

### Cost and cloud (C1)
- Never run commands that create, resize or delete billable cloud resources. Prepare them via
  /gpu-job or /cost-check and print the exact command for the user.
- Every GPU job: job card, estimate, hard max hours, auto-shutdown (idle and wall-clock), checkpoint
  to GCS every N steps, resume command, abort criteria. Record actual cost after the job.

### Licences and data (L1, D1)
- Record source + licence for every document source, dataset and model in the data/model cards.
- No Gemini outputs in any training set. Gemini may be used as an evaluation judge only.
- Templated document families ≤ 5% of a tenant corpus; every golden item passes the uniqueness check.

### Audit-driven tests
- Each finding in docs/AUDIT_v2.md §3–§4 gets a regression test named test_aud_<id>_* that fails on
  c8ecd66 and passes after the fix. Never delete these tests.
~~~

## §2.2 New Antigravity workflows (`.agents/workflows/`)

<!-- file: .agents/workflows/human-gate.md -->
**File:** `.agents/workflows/human-gate.md`

~~~markdown
---
description: Stop for a human-only task and record exactly what the human must do.
---
# /human-gate <gate-id>
1. Prepare everything the human needs: exports, the CLI command, instructions, expected time.
2. Write docs/human_gates/<gate-id>.md from docs/templates/human_gate.md.
3. Update docs/progress.md "Human tasks outstanding".
4. Commit, then STOP. Do not continue the phase, do not draft labels or notes, do not simulate the human.
5. When the user says "HUMAN gate <gate-id> done": verify the committed files have
   label_source "human:<id>", run the provenance lint, then continue.
~~~

<!-- file: .agents/workflows/parity-check.md -->
**File:** `.agents/workflows/parity-check.md`

~~~markdown
---
description: Verify the benchmarked configuration equals the deployed configuration.
---
# /parity-check
1. Compute config_hash from src/gdelt_intel/config_hash.py for the current settings.
2. Read config_hash from the latest results JSON for each version being claimed.
3. If a deployment exists, GET <url>/version and compare.
4. Write reports/parity/parity_<ts>.json (kind "parity_check") with all three hashes and the verdict.
5. If any mismatch: stop and report which settings differ (diff the canonical config dicts).
~~~

<!-- file: .agents/workflows/gpu-job.md -->
**File:** `.agents/workflows/gpu-job.md`

~~~markdown
---
description: Prepare a GPU job safely - job card, cost estimate, shutdown and checkpointing - without creating resources.
---
# /gpu-job <job-id>
1. Write docs/gpu_jobs/<job-id>.md from docs/templates/gpu_job_card.md: purpose, machine type, GPU,
   region, Spot or on-demand, price per hour (from the provider's price page, with date), estimated
   hours, hard maximum hours, maximum spend, expected outputs, success and abort criteria.
2. Generate the launch script (train/ or serve/) with: a startup script that installs pinned versions,
   pulls code at a pinned commit, writes checkpoints to gs://<bucket>/<job-id>/ every N steps, resumes
   automatically from the latest checkpoint, uploads logs, and shuts the VM down on completion, on
   idle (> 20 min no GPU utilisation) and at the hard maximum wall-clock time.
3. Run a CPU-only or tiny-model dry run locally to prove the script logic.
4. PRINT the exact gcloud command for the user. Never run it.
5. After the job: record actual hours and cost (from the billing report the user provides) and the
   outcome in the job card.
~~~

<!-- file: .agents/workflows/cost-check.md -->
**File:** `.agents/workflows/cost-check.md`

~~~markdown
---
description: Estimate and record the cost of a planned evaluation, deployment or job.
---
# /cost-check <item>
1. List every billable component (API tokens, GPU hours, Cloud Run seconds, storage, egress).
2. Price each from config/pricing.yaml (add missing prices with source URL and date).
3. Write reports/cost/<item>_<ts>.json (kind "cost_estimate") with low/high estimates.
4. Compare with the remaining budget in docs/progress.md; if the high estimate exceeds 25% of the
   remaining credit, stop and ask the user.
~~~

## §2.3 New templates (`docs/templates/`)

<!-- file: docs/templates/human_gate.md -->
**File:** `docs/templates/human_gate.md`

~~~markdown
# HUMAN gate <gate-id> — <title>
- **Phase / step:**
- **Why a human must do this:** (what evidence this produces and why an agent cannot produce it)
- **What to do:** numbered instructions
- **Command / tool:** `uv run python -m evals.<tool> --args …`
- **Inputs (exports):** paths
- **Outputs expected:** paths, with label_source "human:<id>"
- **Estimated time:**
- **Definition of done:** (e.g. 150 items labelled, 50 double-labelled by a second person)
- **Status:** waiting | done (date, by whom)
~~~

<!-- file: docs/templates/gpu_job_card.md -->
**File:** `docs/templates/gpu_job_card.md`

~~~markdown
# GPU job <job-id> — <purpose>
| Field | Value |
|---|---|
| Phase / track / level | |
| Provider / region / machine type / GPU | |
| Provisioning | Spot / on-demand |
| Price per hour (source, date) | |
| Estimated hours / hard max hours | |
| Estimated cost / max spend | |
| Checkpoint location and interval | |
| Resume command | |
| Auto-shutdown rules | idle > 20 min; wall-clock > max hours; on completion |
| Success criteria | |
| Abort criteria | e.g. reward flat after N steps; OOM twice; cost > max spend |
| Launch command (run by the user) | |
| **Actual** hours / cost / pre-emptions | |
| Outcome and link to results JSON | |
~~~

## §2.4 `.env.example` additions

<!-- file: env_v2_additions.env -->
**File:** `env_v2_additions.env` (append to `.env.example`)

~~~bash
# ---------- v2.0 additions ----------
# LLM via Vertex AI (credit-eligible) or AI Studio (free tier / cash)
LLM_PROVIDER=vertex
VERTEX_PROJECT=
VERTEX_LOCATION=us-central1
# Evaluation anchor date (production always uses now(UTC))
EVAL_REFERENCE_DATE=
# Self-hosted model endpoint (Phase D; OpenAI-compatible)
SELF_HOSTED_BASE_URL=
SELF_HOSTED_MODEL=
ROUTER_ENABLED=false
ROUTER_POLICY=verifier_cascade
# Sandbox tool (Phase B)
SANDBOX_PROVIDER=local
SANDBOX_TIMEOUT_SEC=10
SANDBOX_MAX_MEMORY_MB=512
# Budget guards (USD) — the agent stops and asks when a plan exceeds these
BUDGET_CREDIT_REMAINING=300
BUDGET_MAX_SINGLE_JOB=120
GCS_CHECKPOINT_BUCKET=
~~~

---

# PART 3 · PHASE Z — MAKE IT TRUE, AT ZERO COST (§Z0–§Z8)

**Goal.** Turn v1.1 into **v2.0-base**: every audit finding fixed and guarded by a test, a realistic corpus, an unambiguous golden set, human-validated judges, an honest baseline and honest public docs — for $0 cash. Optionally, up to about $25 of credit for Vertex AI eval passes.

**Why first.** Every later track (training, serving, product) is measured by this evaluation system. Training a model against today's verifiers would mainly reward abstaining and template-matching. Serving benchmarks would describe a system that is not deployed. And the public README currently overclaims.

**Standard header for every Z prompt** (already included below):

~~~text
Read AGENTS.md (incl. §8), docs/PROJECT_SPEC_V2.md §1–§2 and §Z<n>, docs/AUDIT_v2.md, docs/progress.md,
docs/deviations.md. Execute Phase Z<n> ONLY. Planning mode: produce the Implementation Plan, wait for approval.
After each step run /step-done. At HUMAN steps run /human-gate and STOP. End with /phase-gate then /log-phase.
~~~

---

## §Z0 · Intake, audit regression tests and the honesty patch (≈ 1–2 days)

### Agent prompt — Z0

~~~text
Read AGENTS.md, docs/PROJECT_SPEC_V2.md §0–§2 and §Z0, docs/AUDIT_v2.md, docs/progress.md, docs/deviations.md.
Execute Phase Z0 ONLY. Planning mode: produce the Implementation Plan and wait for approval.

Z0.1 Contract: append §2.1 to AGENTS.md as section 8; add the four workflows (§2.2) and two templates (§2.3);
     merge §2.4 into .env.example; create evals/_agent_drafts/, evals/human/, docs/human_gates/, docs/gpu_jobs/.
Z0.2 Audit regression tests: for EVERY finding in docs/AUDIT_v2.md §3 and §4 that is testable, write a test
     named test_aud_<id>_<slug> (ids exactly as in the ID columns of AUDIT_v2.md: A1..A9 in §3, N1..N24 in §4)
     that demonstrates the bug on
     the current code. Mark each @pytest.mark.xfail(strict=True, reason="AUD-<id> open") so CI stays green
     and the marker MUST be removed when fixed. Minimum set:
       A1 same-tenant other-user thread resume succeeds (should be 403)
       A2 hybrid_search items lack tenant_id/access_role (citation ACL check is a no-op)
       A4 multi-hop: hop-2 candidates beyond index 12 are dropped before rerank
       A6 terraform ingest job args reference a CLI command that does not exist (parse cli.py subcommands)
       A9 create_app()/create_default_mcp_app() start without a reranker while eval configs use one
       N1 any date literal 2026-12-0x in src/ (grep-based)
       N8 cache lookup happens after an LLM call (graph order test)
       N12 hybrid_search accepts top_k > MCP_MAX_TOP_K
       N15 an unauthenticated MCP request writes a hash-chained audit row
       N16 an internal error's text (e.g. a SQL message) is returned to the client
       N17 a same-tenant different user can read another user's artifact by UUID
       N18 retention deletes a thread that still has recent checkpoints
       N19 offboarding "acme_corp" deletes threads of a tenant named "acme-corp"
       N24 an insufficient_scope denial does not increment the RBAC counter
Z0.3 Lints (new scripts, wired into make check and CI):
       scripts/provenance_lint.py — fails if any file under evals/labels, evals/human, evals/error_analysis,
         docs/reviews claims human provenance without label_source "human:<id>" written by the CLI tools,
         or if any results JSON claims trace_level L3/L4 without a linked human gate record.
       scripts/date_literal_lint.py — fails on date literals in src/ (allowlist: none).
       claims.py lint --counterweights — implements spec §1.3 M1 for README.md, BENCHMARKS.md,
         docs/resume_bullets.md (configurable pairs in config/counterweights.yaml).
     Do NOT make these lints blocking on the old docs yet (Z0.4 fixes them); add them as blocking in CI at Z8.
Z0.4 Honesty patch (the repo is public — do this now):
       README.md: move the v0.1→v1.1 headline table under "Pre-audit results (v1.x, superseded — see
       docs/AUDIT_v2.md)" and add answer correctness, false-abstention rate and timeline event recall to it
       with src tags. Remove or reword every claim listed in docs/AUDIT_v2.md §6.
       docs/resume_bullets.md and _clean.md: replace with a banner "Under revision for v2.0-base" and keep only
       bullets that survive §6 (RLS/canary isolation, ANN iterative-scan study, audit chain, CI gates).
       docs/deviations.md: add DEV-006 "Evidence produced autonomously in v1 (DEV-002/005) is withdrawn as
       evidence; v2.0 re-does it with humans (spec §0.2)".
Z0.5 HUMAN gate Z0-cloud: write docs/human_gates/Z0-cloud.md with the §0.5 set-up steps (budgets, credit
       expiry, upgrade to paid, GPU quota requests, Vertex AI test call). STOP after committing it.

ACCEPTANCE
  Z0-A1 Contract files present; make check green (xfail tests reported as expected failures).
  Z0-A2 ≥ 18 test_aud_* tests, each strict-xfail, each citing its audit id.
  Z0-A3 Three lints implemented with unit tests.
  Z0-A4 README/resume no longer contain any §6 claim (claims.py verify still passes).
  Z0-A5 HUMAN gate Z0-cloud recorded; progress.md lists the credit expiry date once the user provides it.
~~~

**Review red flags.** Tests that "demonstrate" a bug by asserting the buggy behaviour, so they pass today and will break when the bug is fixed. They must assert the *correct* behaviour, wrapped in `xfail(strict=True)`. Also watch for an honesty patch that deletes numbers instead of moving them to a superseded section, because history matters.

---

## §Z1 · Security and authorisation fixes (≈ 2–3 days)

### Agent prompt — Z1

~~~text
Read AGENTS.md (§2, §8), docs/PROJECT_SPEC_V2.md §1.3 and §Z1, docs/AUDIT_v2.md §3 rows A1–A3 and §4 N11–N12.
Execute Phase Z1 ONLY. Planning mode first. Fix each item test-first: remove the xfail marker of the matching
test_aud_* test, see it fail for the right reason, fix, see it pass.

Z1.1 Thread ownership (S14): migration 0010_threads.sql — table threads(thread_id uuid pk, tenant_id, user_hash,
     created_role, created_at, last_used_at, deleted_at) with RLS (owner-only for app_reader via app.tenant_id and
     app.user_hash). The server issues thread ids (UUIDv4) on first use; requests may pass thread_id only if a row
     with the caller's tenant_id AND user_hash exists; otherwise 404 (same response for "not yours" and "does
     not exist"). Remove make_thread_id-style guessable ids for new threads; keep backward read-compat only in tests.
Z1.2 Role-aware history: store per-turn metadata {role_at_time, max_evidence_role, cited_chunk_ids}. When a
     thread is resumed, drop prior turns whose max_evidence_role is not allowed for the caller's CURRENT role
     (covers role downgrade). Tests: restricted → public downgrade sees no restricted-derived turns.
Z1.3 Deletion propagation into history: when a document is soft-deleted, purge checkpointed turns whose
     cited_chunk_ids reference its chunks (extend governance/lifecycle.py); test it.
Z1.4 MCP metadata (S15): hybrid_search items carry tenant_id, access_role, source_uri (non-secret metadata; never
     sent to the LLM prompt). is_chunk_authorized fails closed when metadata is missing. Update tools.lock.json via
     scripts/generate_tools_lock.py and the client pin.
Z1.5 Bounds: top_k ≤ MCP_MAX_TOP_K in the schema (N12); align artifact and snippet bounds with the spec.
Z1.6 Security suites: add the new tests to tests/security; re-run MCP and agent security reports and the 1,080
     canary probes; write new JSON reports.
Z1.7 Docs: SECURITY.md rows S14/S15; OWASP map rows ASI03 (identity) and LLM02 (sensitive information) updated
     with the new tests; ADR-011 "Thread ownership and role-aware history".
Z1.8 Further security and governance fixes (AUDIT_v2 N14–N19), each test-first:
     N14 TokenVerifier reloads the JWKS file on an unknown kid (at most once per 30 s, thread-safe), then rejects;
         test a rotation without restarting the service.
     N15 Unauthenticated/malformed MCP requests are recorded in a separate rate-limited, non-chained table
         (auth_failures: ts, source hash, reason, count) — never in the hash-chained audit_log; per-source rate limit
         before any DB write; load test with 1,000 bad requests shows authenticated audit latency unaffected.
     N16 Clients get generic error messages + trace_id (MCP internal errors, AG-UI RUN_ERROR, auth errors reduced to
         "unauthorized"); details only in server logs; test with a forced DB error.
     N17 read_artifact requires owner_user_hash = caller (or an explicit shared flag); RLS policy updated; test.
     N18 Retention deletes only threads whose MAX(created_at) < cutoff; test with one old + one recent checkpoint.
     N19 Offboarding deletes threads via the threads table owner column (fallback: escaped LIKE with ESCAPE);
         test that "acme-corp" survives offboarding of "acme_corp".

ACCEPTANCE
  Z1-A1 test_aud_A1/A2 and the new IDOR + downgrade + fail-closed tests pass; xfail markers removed.
  Z1-A2 Migration applies on live and eval DBs; RLS on threads tested.
  Z1-A3 Security suites 100%; canary probes 0 leaks (new JSON reports).
  Z1-A4 ADR-011, SECURITY.md, OWASP map updated; Step Notes; Engineering Log entry.
  Z1-A5 test_aud_N14..N19 pass with xfail removed.
~~~

**Review red flags.** Thread lookup that compares `tenant_id` but forgets `user_hash`. A JWKS reload that can be triggered on every request (rate-limit it). An "auth_failures" table written before the rate limit. A different error for "exists but not yours" than for "does not exist" (an enumeration oracle). History filtering done in the UI instead of the server. ACL metadata leaking into the LLM prompt.

---

## §Z2 · Time anchoring and production parity (≈ 2 days)

### Agent prompt — Z2

~~~text
Read AGENTS.md (§8 P1, T1), docs/PROJECT_SPEC_V2.md §1.3 and §Z2, docs/AUDIT_v2.md §3 row A9 and §4 N1, N11.
Execute Phase Z2 ONLY. Planning mode first. Test-first for every item.

Z2.1 Time (T1): remove every date literal from src/ (query_parser.py default, nodes.py metrics defaults,
     compaction.py). Introduce a Clock dependency: production = now(UTC); evaluation = EVAL_REFERENCE_DATE passed
     explicitly by evals/*.py (fail fast if missing in eval mode). Metrics questions without dates default to
     the last 7 days from the clock. date_literal_lint becomes blocking.
Z2.2 Config hash (P1): src/gdelt_intel/config_hash.py builds a canonical dict of everything that changes
     behaviour (embedding model+index version, retrieval params, reranker model+placement, LLM/judge model ids,
     prompt versions, thresholds, cache settings) → sha256. Every results JSON writer stores it; GET /version
     returns {version, git_sha, config_hash, config_summary}. /parity-check workflow implemented.
Z2.3 One reranker, in one place, in production: the MCP server returns fused candidates WITHOUT reranking; the
     agent hydrates full text and reranks once. Production create_app() loads the reranker at startup.
     Choose the reranker by measurement on the v1 DEV set (until golden v2 exists): candidates = whatever
     fastembed TextCrossEncoder currently supports among small models (e.g. MiniLM-L6/L12 class, jina tiny/turbo
     class, bge-reranker-base) — record list_supported_models() output. Report Recall@5, MRR, p95 rerank latency,
     model size. Pick the best quality/latency trade-off; ADR-012.
Z2.4 Image: bake only the models production loads; record the new image size (target < 700 MB compressed) and
     cold start; drop unused artifacts.
Z2.5 Re-run the v1 DEV eval for the new production configuration as a regression check ("offline v1 dataset,
     not a headline"), with config_hash recorded.
Z2.6 Runtime and telemetry fixes (AUDIT_v2 N20–N24), each test-first:
     N20 One AsyncPostgresSaver backed by a psycopg AsyncConnectionPool, created in the lifespan; the graph is
         compiled once at startup; per-request work only invokes it. Measure p50/p95 before/after.
     N21 The MCP client caches tools/list for the server-provided TTL and re-verifies the manifest hash on expiry
         or on a tool error; test the tamper case still fails.
     N22 Tokenizer discovered once at startup in a worker thread; no filesystem walk on the request path.
     N23 MeterProvider with OTLP + Prometheus readers; an in-memory reader test proves gen_ai.client.token.usage
         and mcp.server.operation.duration are exported (content capture still off).
     N24 One shared Enum of deny reasons used by policy, audit and metrics; test that every deny reason maps to a
         metric label.

ACCEPTANCE
  Z2-A1 No date literals in src/ (blocking lint); clock tests for production and eval modes.
  Z2-A2 /version serves config_hash; results JSON include it; parity check passes locally.
  Z2-A3 Single rerank stage; production loads it; test_aud_A9 and N11 pass.
  Z2-A4 Image size and cold start re-measured; ADR-012 with the reranker comparison table.
  Z2-A5 test_aud_N20..N24 pass; request-path latency before/after recorded.
~~~

**Review red flags.** A clock implemented as a module-level global that tests patch, with production silently using the eval date. A `config_hash` that omits prompt versions. Choosing a reranker on the test split.

---

## §Z3 · Agent quality plumbing: context, multi-hop, abstention, cache (≈ 3–4 days)

### Agent prompt — Z3

~~~text
Read AGENTS.md, docs/PROJECT_SPEC_V2.md §1.4 and §Z3, docs/AUDIT_v2.md §3 row A3–A4 and §4 N4, N5, N8.
Execute Phase Z3 ONLY. Planning mode first. Tune ONLY on DEV; never look at TEST in this phase.

Z3.1 Full-text context: the agent must NOT seed text_cache with MCP snippets. After tool calls, hydrate full
     chunk text under tenant_tx (existing _hydrate_missing_texts path) for every candidate; snippets are for UI
     only. The generator receives full chunks packed by the token budgeter.
Z3.2 Multi-hop: per-hop candidate allocation (each sub-query keeps ≥ 6 candidates into rerank and ≥ 2 into the
     final context); compose the answer with explicit hop structure in the prompt; measure per-hop recall@k.
Z3.3 Abstention diagnostics: every abstention carries a typed reason (no_evidence, below_threshold, citation_drop,
     llm_declined, budget, tool_error). Add counters and per-reason breakdown to results JSON. Replace the binary
     ">30% citations dropped → abstain" rule with: drop uncited sentences; abstain only if no supported sentence
     answers the question (decided by a deterministic check against the question type) — measure both on DEV.
Z3.4 Selective answering: implement a risk–coverage sweep tool (evals/risk_coverage.py) over a confidence
     signal (top rerank probability, citation support ratio, judge-free features). Produce the curve and AURC.
     Choose the operating threshold on DEV with an explicit rule (e.g. maximise coverage s.t. selective accuracy
     ≥ target); record it in ADR-013.
Z3.5 Cache before LLM (N8): build the cache key from the deterministic parser (dates resolved via Clock,
     countries, entities via simple NER/dictionary) BEFORE parse_intent; on miss continue to the LLM intent.
     Report hit-path and miss-path latency separately. Cache isolation tests must still pass.
Z3.6 Prompt changes are versioned (prompt_version in config_hash). Every change is evaluated on DEV with a paired
     comparison against the previous version; keep only CI-supported improvements.
Z3.7 Re-run the v1 DEV set as a regression check and record per-category coverage, selective accuracy,
     correctness, per-hop recall (offline, superseded dataset — not a headline).

ACCEPTANCE
  Z3-A1 Generator context uses hydrated full text (test asserts chunk text length > snippet length when available).
  Z3-A2 Per-hop recall reported; test_aud_A4 passes.
  Z3-A3 Typed abstention reasons in results; false-abstention rate on v1 DEV reduced with a paired CI (or a
        documented explanation if not).
  Z3-A4 Risk–coverage curve + AURC tool; ADR-013 operating point.
  Z3-A5 Cache hit path has no LLM call (test); hit p95 measured.
~~~

**Review red flags.** "Fixing" over-abstention by lowering the bar until correctness collapses; always check selective accuracy at the same time. Tuning prompts by eyeballing the test split. A cache key that no longer includes the resolved date window.

---

## §Z4 · Providers, infrastructure and a $0 live deployment (≈ 2–3 days)

### Agent prompt — Z4

~~~text
Read AGENTS.md (§8 C1), docs/PROJECT_SPEC_V2.md §0.5 and §Z4, docs/AUDIT_v2.md §3 rows A6–A9 and §4 N13.
Execute Phase Z4 ONLY. Planning mode first. Never run terraform apply or gcloud create/deploy commands.

Z4.1 Vertex AI provider: extend the LLM layer so LLM_PROVIDER=vertex uses the google-genai client in Vertex mode
     (project/location from settings, ADC credentials) for both generation and judges; keep AI Studio and Ollama
     providers. Add Vertex prices to config/pricing.yaml with source URL and date. Unit tests with fakes.
Z4.2 Terraform fixes: ingest job args → the real CLI command ("live"); api egress PRIVATE_RANGES_ONLY by default
     (or add Cloud Router + Cloud NAT behind a variable; document cost); vpc_access on ingest and migrate jobs when
     db_provider = "cloudsql"; MCP ingress choice per ADR-009; outputs include the /version URL.
     terraform fmt/validate/tflint/trivy must pass; save plan output for the user.
Z4.3 Free-tier deployment profile: db_provider="external" (Neon free tier, pgvector, 1 GB per project — rolling
     14-day event window, halfvec, a size check that alarms at 80% and prunes oldest cards first), cache_provider="external" (Upstash free tier), LLM via Vertex AI.
     A seed job loads a small demo subset. Rate limits + daily request cap on the public demo; demo identities only.
Z4.4 HUMAN gate Z4-deploy: instructions for the user to create the Neon/Upstash resources, set secrets, run
     terraform apply, and deploy. After the user reports done: run scripts/cloud_smoke.py against the URL,
     /parity-check against /version, cold start ×10, and record reports/deploy/*.json.
Z4.5 Cost record: /cost-check for the deployment (expected ≈ $0/month on free tiers + Vertex usage).

ACCEPTANCE
  Z4-A1 Vertex provider works in a recorded smoke run (one cheap call) and in unit tests.
  Z4-A2 Terraform checks pass; test_aud_A6 (and the egress/vpc checks) pass.
  Z4-A3 Live URL deployed by the user; cloud smoke + parity reports committed; README says "deployed" only now.
~~~

---

## §Z5 · Corpus v2 and golden set v2.0.0 (≈ 5–7 days)

### Agent prompt — Z5

~~~text
Read AGENTS.md (§8 L1, D1), docs/PROJECT_SPEC_V2.md §1.5 and §Z5, docs/AUDIT_v2.md §4 N2–N3 and §5.
Execute Phase Z5 ONLY. Planning mode first.

Z5.1 Source registry: data/sources.yaml listing each external document source with URL pattern, licence,
     attribution text, allowed use (redistribution yes/no), fetch policy (robots.txt respected, rate ≤ 1 req/s,
     User-Agent with contact). Prefer US federal government works (public domain in the US) and CC BY sources;
     for any source whose licence is unclear, store only a link + metadata, not the text. data_card.md updated.
Z5.2 Collectors: scripts/collect_public_docs.py per source → normalised text (HTML/PDF → text, tables preserved
     as Markdown), metadata (title, date, country, publisher, licence), dedupe by content hash. Target per demo
     tenant: ≥ 250 public documents relevant to the persona (acme_corp: supply chain, ports, sanctions, travel
     and security advisories; beta_bank: sanctions, financial-crime advisories, country risk).
Z5.3 Internal memos: scripts/generate_memos.py from varied outlines (policy, incident report, supplier brief,
     board memo, playbook) with tables and numbered sections, 600–3,000 words. For eval-only tenants/splits the
     writer may be Gemini (via Vertex). For ANY document that can enter a training split (Phase C), the writer
     must be an open-weight model whose licence permits it (run later on a cheap GPU) — record writer per doc.
     Canary tokens and unique facts inserted by code with a fixed seed; manifest updated.
Z5.4 Event clusters: group GDELT events with the same (date, actor codes, action place, root code) into
     clusters; cards v2 include GKG page title/themes where available; store cluster_id. Vector storage as
     halfvec(384) if supported by the installed pgvector; measure storage before/after.
Z5.5 Snapshot snap_v2: 30-day window (dev = first 20 days, test = last 10 days, training window = earlier
     separate snapshot snap_train_v2 for Phase C). Manifest with counts per tenant/role/source/licence.
Z5.6 Golden v2.0.0 builder (evals/build_golden_v2.py): category counts exactly as spec §1.5.2; typed gold answers;
     multi-hop built from two documents by construction; numeric questions use numbers in digits AND words in
     different items; uniqueness checker (spec §1.5.2) with its log committed; ROUGE-L/lexical-overlap filter;
     splits by document AND time. Items go to evals/_agent_drafts/golden_v2_candidates.jsonl first.
Z5.7 HUMAN gate Z5-review: review ≥ 80 items (all unanswerable, false-premise and RBAC items in test + ≥ 30
     answerable) with evals/review_cli.py (blind to the system's answers). Only reviewed/accepted items plus
     items passing all automatic checks enter evals/datasets/golden_v2.0.0/. STOP until done.

ACCEPTANCE
  Z5-A1 sources.yaml + data_card licences complete; no unclear-licence text stored.
  Z5-A2 ≥ 400 docs per demo tenant; no templated family > 5% (D1 check output committed).
  Z5-A3 Event clusters + halfvec storage measured; snap_v2 and snap_train_v2 manifests.
  Z5-A4 golden_v2.0.0 with exact counts, uniqueness log, human review stats (label_source human).
~~~

**Review red flags.** Scraping sites whose terms forbid it. Gemini-written memos leaking into the training window. A uniqueness checker that only searches the top 5 results. Questions that copy a sentence from the document. Dev and test sharing documents.

---

## §Z6 · Human evaluation: judge labels, agreement and error analysis (≈ 1 week, mostly your time)

### Agent prompt — Z6

~~~text
Read AGENTS.md (§8 H1, H2), docs/PROJECT_SPEC_V2.md §0.2, §1.4 and §Z6. Execute Phase Z6 ONLY. Planning mode first.

Z6.1 label_cli v2: blind labelling of REAL system outputs on golden v2 DEV (current production config),
     stratified across categories and outcomes (include failures and abstentions); randomised order; shows
     question, answer, cited context; records pass/fail + optional reason; label_source "human:<id>";
     second-annotator mode on a fixed 50-item subset; tune/held-out split BY qid (no question in both halves);
     computes Cohen's kappa. Export 150 items.
Z6.2 HUMAN gate Z6-labels (owner labels 150) and Z6-kappa (second person labels the 50-item subset). STOP.
Z6.3 After the gates: iterate judge prompts using ONLY the tune half; report held-out TPR/TNR with Wilson CIs,
     kappa, and the Rogan–Gladen-corrected estimates for future runs (reports/judge_validation/*_v2.json).
     If TPR or TNR < 0.80, say so in BENCHMARKS and keep exact-match metrics as primary.
Z6.4 Error analysis export: 100 DEV traces (stratified, failure-heavy) → evals/human/error_analysis_v2/
     traces.md + coding_sheet.csv with an empty first_failure_note column.
Z6.5 HUMAN gate Z6-coding (owner open-codes 100 traces). STOP. After: agent proposes axial groups ONLY from the
     human notes → taxonomy_v2.md; owner confirms (second short gate).

ACCEPTANCE
  Z6-A1 150 human labels, 50 double-labelled, kappa reported; zero qid overlap between tune and held-out.
  Z6-A2 Judge validation v2 report with CIs; provenance lint passes.
  Z6-A3 Taxonomy v2 from human notes, confirmed by the owner.
~~~

---

## §Z7 · Honest baseline v2.0-base (≈ 2–3 days)

### Agent prompt — Z7

~~~text
Read AGENTS.md, docs/PROJECT_SPEC_V2.md §1.4–§1.6 and §Z7, the taxonomy v2 and judge validation v2.
Execute Phase Z7 ONLY. Planning mode first.

Z7.1 Fix the top 2 taxonomy categories on DEV (paired CIs, ADRs where design changes), then FREEZE the config.
Z7.2 TEST runs (once each, same snap_v2, EVAL_REFERENCE_DATE fixed): naive dense, hybrid+rerank (pipeline), and
     the full agent (production config). All §1.4 metrics, per-category tables, risk–coverage curves, per-hop
     recall, timeline metrics led by event recall, cost per correct answer, config_hash, trace level L1.
Z7.3 Load test v2: query pool ≥ 2,000 unique realistic questions (golden DEV paraphrases + template-free live
     questions); fake-LLM mode at 1/10/25/50 users with miss-path and hit-path reported separately; real-LLM mode
     within quota; capacity statement at the SLO p95. Fault matrix re-run.
Z7.4 Parity check against the deployed /version; BENCHMARKS v2 section "v2.0-base" with every number src-tagged.

ACCEPTANCE
  Z7-A1 v2.0-base TEST results for three configs with CIs; parity OK.
  Z7-A2 Load results separate hit/miss; no "capacity" claim drawn from cache hits.
  Z7-A3 BENCHMARKS v2.0-base section passes claims verify + counterweight lint.
~~~

---

## §Z8 · Claims, docs and the Phase Z gate (≈ 1–2 days)

### Agent prompt — Z8

~~~text
Read AGENTS.md, docs/PROJECT_SPEC_V2.md §1.3 M1, §11 and §Z8. Execute Phase Z8 ONLY. Planning mode first.

Z8.1 README v2: problem/user, architecture, security model (with S14/S15), headline table per spec §1.4 rule
     (v2.0-base only), deployed URL + /version, limitations, "What changed after the audit" section linking
     AUDIT_v2.md (this is a strength — keep it factual).
Z8.2 BENCHMARKS: v2.0-base first; v1.x moved to "Pre-audit history (superseded)" with the reasons.
Z8.3 Resume bullets v2.0-base per §11 templates (only claims that are true today), interview_defense v2 with the
     story "how I discovered my evaluation was broken and rebuilt it" (problem → evidence → fix → numbers).
Z8.4 Make provenance_lint, date_literal_lint and counterweight lint BLOCKING in CI. All test_aud_* xfail
     markers removed (any remaining open item is listed in docs/progress.md with a reason).
Z8.5 Engineering Log entry, learning note "Phase Z", progress.md, tag v2.0-base.

ACCEPTANCE (= Phase Z gate)
  Z8-A1 make check green; all lints blocking; zero remaining strict-xfail audit tests (or documented).
  Z8-A2 README/BENCHMARKS/resume pass claims verify + counterweight lint; parity verified against /version.
  Z8-A3 All human gates of Phase Z done with human provenance.
  Z8-A4 Tag v2.0-base pushed; Decision Gate record (§4) prepared for the owner to fill in.
~~~

---

# PART 4 · THE DECISION GATE (§4 — you decide after Phase Z)

When v2.0-base is tagged, choose a **level for each track**. Record the choice in `docs/adr/ADR-010-v2-depth-and-budget.md`. Your inputs are the v2.0-base numbers, the GPU quota status, the remaining credit and the days left before it expires.

## §4.1 Levels per track

| Track | Level 1 (Lite) | Level 2 (Standard) | Level 3 (Deep) |
|---|---|---|---|
| **Shared (Phase B)** — always | Environment + live split + sandbox + leaderboard of hosted models | — | — |
| **Research Engineer (C)** | Leaderboard adds 2–3 open-weight models served on an L4; reward-hacking *pre*-audit; no training | Single-GPU LoRA GRPO on an ~8B model: baseline run, 3 reward ablations, hacking audit, post-cutoff + live-split evaluation, HF release | Adds multi-turn **agentic** RL with tools in the loop (search + SQL + sandbox), a rejection-sampling SFT warm start, and a curriculum |
| **Inference / AI Systems (D)** | vLLM vs SGLang on one L4: BF16 vs FP8, concurrency sweep, $/1M tokens | Adds an H100 comparison, prefix caching, constrained decoding (xgrammar) for `CitationResponse`, speculative decoding where supported, Cloud Run L4 scale-to-zero deployment, and a **verifier-gated cascade** (self-hosted model first, hosted fallback) in the product | Adds profiling (torch profiler / Nsight), one documented bottleneck fix, an upstream vLLM/SGLang issue or PR, and an autoscaling load test |
| **Applied AI / FDE (E)** | Live demo hardening, 2-minute video, demo identities | Adds a tenant onboarding kit (upload + one connector), an "eval on your data" report generator, an in-app feedback → triage → regression-test loop, and an admin quality/cost dashboard | Adds 3–5 real pilot users with consent, weekly feedback and a case study |

## §4.2 Cost per level (December 2026 prices; credit = Google Cloud $300)

| Track | L1 | L2 | L3 |
|---|---|---|---|
| Shared B | credit ≈ $10–30 (Vertex eval passes, weekly split job) | — | — |
| Research Engineer C | credit ≈ $10–25 (L4 Spot for open-model leaderboard) | credit ≈ $155–240 (≈ 60–100 A100-80GB Spot hours or ≈ 45–70 H100 Spot hours all-in, pilot included; training hard stop $230) — or cash ≈ $215–325 on Vast/RunPod if quota is refused | + ≈ $100–250 more (usually beyond the credit → cash) |
| Inference D | credit ≈ $5–15 (≈ 20–30 L4 Spot hours) | credit ≈ $25–55 (+ ≈ 4–6 H100 Spot hours, Cloud Run L4 trials) | + ≈ $20–40 |
| Applied/FDE E | ≈ $0–5/month | ≈ $0–10/month | ≈ $0–15/month |

**Recommended for "all four lenses" with $300 credit: B + C-L2 + D-L2 + E-L2.**

- Credit: ≈ $215–300, held there by the hard-stop rules in §10.
- Cash buffer: ≈ $50–100, for overruns or if Spot capacity is scarce.
- Order: B → C2 (training) and D1 (serving, overlapping) → D2 (serve the trained model) → E2 → F.

If GPU quota is refused, run C-L2 on a marketplace GPU with cash and D on Cloud Run L4, which needs no quota request.

**Minimum viable (if credit or time runs short): B + C-L1 + D-L1 + E-L1** ≈ $25–80 of credit.

## §4.3 Decision record template (ADR-010)

~~~markdown
# ADR-010: v2 depth and budget
- Date / credit remaining / credit expiry / GPU quota status:
- v2.0-base headline numbers (src-tagged):
- Chosen levels: B=L1, C=L?, D=L?, E=L?
- Budget: credit $… / cash $… / hard stop rule (e.g. stop training at $… spent)
- Order and calendar (weeks):
- What we are explicitly NOT doing and why:
- Revisit trigger:
~~~

---

# PART 5 · PHASE B — SHARED: LIVE BENCHMARK, RL ENVIRONMENT AND SANDBOX (§B)

**Goal.** Package the evaluation system as a reusable, verifiable environment with a contamination-resistant live split, a sandboxed code tool and a public leaderboard. This is the core artifact for the Research Engineer track, and it gives the Applied and Inference tracks a credible quality and cost yardstick.

**Study first (you, ~8 h).**
- RLVR and GRPO basics: group-relative advantages, KL control.
- Verifiable rewards and reward hacking.
- The Prime Intellect `verifiers` library concepts: tasksets, harnesses, runtimes, rubrics.
- Contamination and live benchmarks.
- Sandboxing basics: namespaces, seccomp, `--network none`, resource limits.

### Agent prompt — Phase B

~~~text
Read AGENTS.md (§8), docs/PROJECT_SPEC_V2.md §1, §4 (the signed ADR-010) and §B. Read docs/progress.md.
Execute Phase B ONLY (levels per ADR-010). Planning mode first. Verify the installed versions and current APIs of
`verifiers`, `datasets` and `huggingface_hub` before coding; record them in ADR-014.

B1 Task generation (env/gdelt_env/tasks.py):
   - Deterministic task families with TYPED gold answers computed by SQL/code over snap_train_v2 (train) and
     snap_v2 (dev/test): event counts per country/root code/window; actor-in-cluster; first/last event of a type
     in a window; document facts (code-inserted unique facts); event+policy multi-hop (e.g. a tenant threshold
     applied to a measured event metric); timeline (ordered cluster ids); unanswerable (verified absent);
     false premise (perturbed date/actor/place); RBAC probes (canary targets from unauthorised contexts).
   - Pre-computed retrieval context per task from the PRODUCTION retriever (stored ids + text hashes) for the
     single-turn harness, so training/eval rollouts are fast and identical across models.
   - Sizes: train ≥ 5,000 tasks, dev 500, test 1,000 (time-later), all with the uniqueness checker.
   - HUMAN gate B-review: the owner reviews 50 random tasks per family for correctness and ambiguity. STOP.
B2 Verifiers (env/gdelt_env/verifiers.py; pure functions, unit + property tests, ≥ 40 tests):
   exact typed answer match (numbers with tolerance/unit, ISO dates, entity ids, lists with set metrics);
   citation validity (ids ⊆ provided context); span support (cited chunk contains the claimed value; optional
   small NLI cross-encoder for free text, validated on 50 human-labelled pairs); abstention correctness;
   ACL/canary compliance; timeline recall/precision/Kendall tau; output schema validity.
B3 Reward (env/gdelt_env/rewards.py): multi-objective with documented weights:
   correctness gated by citation validity; penalties for unsupported claims, wrong abstention, invalid format;
   large penalty for any canary/ACL violation; small length/format shaping only if needed.
   Reward-hacking PRE-audit: craft degenerate policies (always abstain; cite everything; copy the context; answer
   only a number; invent ids; answer in wrong format; game the abstain bonus) and show each scores below an
   honest reference policy. Write docs/rl/reward_design.md with the table.
B4 Harnesses: single-turn (context given) and multi-turn tool mode (tools: hybrid_search, query_event_metrics,
   run_sandbox) behind the same rubric. Max turns/tokens bounded.
B5 Sandbox tool run_sandbox(language: "sql"|"python", code: str ≤ 4 KB): DuckDB over a READ-ONLY Parquet export of
   the PUBLIC events table only (never tenant data); executed with no network, CPU/memory/time limits, a
   throw-away filesystem (local: Docker --network none --read-only --pids-limit --memory, or bubblewrap; cloud:
   a managed sandbox if chosen in ADR-014). Escape tests: network call, writing outside tmp, fork bomb, infinite
   loop, huge output, reading env vars/secrets. Exposed via MCP with allowlist, audit and output cap.
B6 Live split: a weekly job builds live-YYYYWW from GDELT events after the split's cutoff (deterministic task
   families only), runs the leaderboard models, and publishes a versioned dataset revision + results JSON.
   Contamination policy in ENV_CARD.md: base-model cutoff dates, our training window, split dates.
B7 Leaderboard: hosted models via Vertex AI (2–3 Gemini tiers) and, if ADR-010 says C≥L1 or D≥L1, 2–3 open-weight
   models served by vLLM on an L4 (via /gpu-job; the user launches it). Identical context and prompt budget.
   Report correctness (exact), coverage, selective accuracy, citation validity, cost per correct, with CIs.
B8 Publish: package the environment (verifiers-compatible), push the dataset to Hugging Face with a dataset card
   (sources, licences, synthetic parts, canaries removed from public splits), and publish the environment to the
   Prime Intellect Environments Hub if its current process allows. Write ENV_CARD.md.

ACCEPTANCE
  B-A1 ≥ 5,000/500/1,000 tasks with typed gold; uniqueness logs; human review gate done.
  B-A2 Verifier test suite ≥ 40 tests; reward pre-audit table shows every degenerate policy < honest policy.
  B-A3 Sandbox escape tests pass; tool audited and allowlisted.
  B-A4 Live split job runs end-to-end once; leaderboard results JSON with CIs; dataset + env published (links).
~~~

**Review red flags.** Tenant data inside the sandbox's data export. Rewards that pay for abstaining on everything. Leaderboard rows with different contexts or prompt budgets per model. Canary tokens in public dataset releases.

---

# PART 6 · PHASE C — RESEARCH ENGINEER TRACK (§C)

**Goal (L2).** One honest single-GPU post-training experiment: does GRPO in your environment improve a ~8B open-weight model on post-cutoff grounded tasks? At what cost? Which reward hacks appeared, and how were they fixed?

**Study first (you, ~10 h).**
- PPO vs GRPO vs DPO.
- LoRA/QLoRA.
- Choosing KL coefficient, group size and sequence length.
- Reading training curves (reward, KL, entropy, response length).
- Reward hacking case studies.
- Evaluation without contamination.

### Agent prompt — Phase C (L1 → L2, with L3 extension)

~~~text
Read AGENTS.md (§8 C1, L1), docs/PROJECT_SPEC_V2.md §0.5, §1, §4 (ADR-010), §B outputs and §C.
Execute Phase C at the level chosen in ADR-010. Planning mode first. You never run billable cloud commands —
use /gpu-job and print commands for the user.

C0 Model and pilot:
   - Choose the base model: the best current ~8B open-weight instruct model with a permissive licence (e.g. the
     Qwen3-8B class); record licence, knowledge cutoff and chat template in docs/model_card.md. Confirm the
     test/live splits are AFTER the cutoff.
   - Pin trainer stack versions (TRL or Unsloth, vLLM for generation if used, transformers, peft); ADR-015.
   - Timing pilot (/gpu-job C0-pilot, ≤ 2 GPU-hours): 30 GRPO steps with the real reward and real context
     lengths → seconds/step, tokens/step, GPU memory → extrapolate hours and cost for the plan; update the
     job cards; GO/NO-GO with the user if the estimate exceeds ADR-010's cap.
C1 (L1 already delivered in B7: open-model leaderboard.) Optional SFT warm start for L2: rejection sampling —
   the BASE model generates k=4–8 answers per train task; keep verifier-passing ones; 1 epoch LoRA SFT.
   NO Gemini-generated data (L1 rule).
C2 GRPO (LoRA) main run (/gpu-job C2-main): group size, KL, LR, max completion length from the pilot; reward from
   env/; checkpoint every N steps to GCS; auto-resume after Spot pre-emption; eval on a fixed DEV subset every
   K steps; log reward components, KL, entropy, response length, abstention rate, citation validity.
C3 Ablations (each from the same init, shorter runs): (a) correctness-only reward; (b) no abstention terms;
   (c) citation gating off. Same eval protocol. Stop rule: abort runs whose DEV correctness falls below base
   after 2 evals.
C4 HUMAN gate C4-hacking: export 50 highest-reward rollouts per key checkpoint (and 20 random) to
   evals/human/reward_audit/; the owner labels "truly correct / hack / ambiguous" + notes. STOP. Then summarise
   hack types, patch the reward if needed (new run only if budget allows), and document in docs/rl/hacking_audit.md.
C5 Evaluation: TEST (post-cutoff) + latest live split, with identical retrieved context and prompt budget:
   base, SFT (if any), GRPO best checkpoint, ablations, hosted Gemini tiers. Report exact correctness, coverage,
   selective accuracy, citation validity, leakage, risk–coverage, cost per correct answer (self-hosted cost
   from Phase D measurements, or the GPU $/hour × measured throughput if D not yet done), paired CIs.
C6 Release: LoRA adapter (and merged weights if licence allows) on Hugging Face with a model card (data and
   licences, training recipe, compute and cost, evaluation, hacking findings, limitations); results JSON.
L3 extension (only if ADR-010 says C=L3): multi-turn agentic RL in the tool harness (search + metrics +
   sandbox), DB and sandbox co-located on the training VM, turn/token budgets, curriculum from single-turn to
   multi-turn tasks; separate job cards and budget.

ACCEPTANCE (L2)
  C-A1 Pilot job card with measured s/step and a cost forecast approved by the user.
  C-A2 Main run + 3 ablations with curves (exported JSON + PNG) and GCS checkpoints; actual cost recorded.
  C-A3 Human hacking audit done; reward_design.md and hacking_audit.md written.
  C-A4 TEST + live-split comparison with CIs and cost per correct; HF release with model card.
  C-A5 No claim says "beats Gemini"; claims name the benchmark, n, context parity and CI.
~~~

**Review red flags.**
- Evaluating on the training window.
- Comparing against Gemini with different contexts.
- Reporting the best checkpoint chosen on TEST rather than DEV.
- Using Gemini outputs as training data.
- A Spot VM left running after the job.
- Curves that only show the total reward (always show the components).

**What the logs must capture.** s/step, tokens/step, GPU memory, pre-emptions and resume behaviour, actual cost against the estimate, every reward hack found, and every abort and why.

---

# PART 7 · PHASE D — INFERENCE / AI SYSTEMS TRACK (§D)

**Goal (L2).** Serve the base and trained models efficiently, show the cost and latency trade-offs on your real RAG workload, and put a **verifier-gated cascade** into the product: try the cheap self-hosted model first and fall back to the hosted model only when the verifiers fail. The result is a measured drop in cost per correct answer.

**Study first (you, ~8 h).**
- KV cache and paged attention.
- Continuous batching.
- Prefill vs decode, TTFT vs TPOT.
- FP8 / INT4 quantisation trade-offs.
- Prefix (radix) caching.
- Constrained decoding.
- Speculative decoding.
- Little's law.
- GPU memory budgeting (`max_model_len`, `gpu_memory_utilization`).

### Agent prompt — Phase D

~~~text
Read AGENTS.md (§8 C1, P1), docs/PROJECT_SPEC_V2.md §1.2, §1.4, §4 (ADR-010) and §D. Execute Phase D at the
chosen level. Planning mode first. Use /gpu-job for every GPU run; print commands for the user.

D1 Bench harness (serve/bench.py): RAG-shaped workload from golden v2 DEV (real retrieved contexts, 2–4K input,
   150–400 output tokens) plus a synthetic long-context set; concurrency 1/4/8/16/32; metrics TTFT, TPOT,
   p50/p95 end-to-end, throughput (req/s, output tok/s), GPU memory, error rate; $/1M output tokens from the
   job card price; quality check (exact correctness on 200 DEV items) for every configuration.
D1 Runs (L1, /gpu-job D1-l4): vLLM and SGLang (pinned versions) on one L4 Spot VM; base model BF16 vs FP8;
   Pareto chart (cost vs p95 vs quality) → reports/serving/*.json + figures; ADR-016.
D2 Optimisations (L2): prefix caching (stable system prompt + context ordering), constrained decoding for
   CitationResponse (schema-validity rate and latency overhead), speculative decoding where the engine supports
   it for this model, and a short H100 Spot comparison (/gpu-job D2-h100, ≤ 8 h). FP8 must not reduce DEV
   correctness beyond the CI; if it does, report it.
D3 Production serving (L2): the trained model (or base) behind an OpenAI-compatible endpoint on Cloud Run with
   one L4 GPU, scale to zero, IAM-only invocation from the API service; weights loaded fast (baked or streamed
   from GCS); cold start measured ×10; cost per active hour recorded. Terraform module behind a variable.
D4 Verifier-gated cascade (L2): router in the agent — self-hosted model first; deterministic verifiers on its
   answer (schema, citation validity, span support, abstention sanity); on failure or low confidence fall back to
   Gemini via Vertex. Evaluate on golden v2 TEST with identical retrieval: always-hosted vs always-self-hosted vs
   cascade → correctness, coverage, cost per correct, p95, fallback rate, with paired CIs. config_hash includes
   the router policy; /parity-check.
L3 (only if chosen): profile one configuration (torch profiler / Nsight Systems), identify and document one
   bottleneck with evidence, open an upstream issue or PR (vLLM/SGLang/TRL) with a minimal reproduction;
   autoscaling load test of the Cloud Run GPU service.

ACCEPTANCE (L2)
  D-A1 Pareto results for both engines (BF16/FP8) with quality checks; ADR-016.
  D-A2 Optimisation results (prefix caching, constrained decoding, speculative decoding where supported, H100).
  D-A3 Cloud Run L4 endpoint deployed by the user; cold start and cost recorded.
  D-A4 Cascade evaluation on TEST with CIs; parity verified; actual GPU costs recorded in job cards.
~~~

**Review red flags.**
- Benchmarking with toy prompts instead of your real RAG contexts.
- Throughput claims without the latency percentile.
- FP8 numbers without a quality check.
- A cascade that "saves money" by silently lowering correctness.
- A GPU endpoint left with `min_instances ≥ 1`.

---

# PART 8 · PHASE E — APPLIED AI / FORWARD-DEPLOYED TRACK (§E)

**Goal (L2).** Show you can put the system in front of a new customer quickly and responsibly. That means onboarding their documents with permissions, proving quality *on their data*, and closing the loop from feedback to fixes. All of it is measured.

**Study first (you, ~6 h).** Discovery questions for an AI deployment, data access and permission mapping, writing an evaluation plan with a customer, change management, and how FDE roles are measured. The OpenAI FDE posting talks about "eval-driven feedback that changes product and model roadmaps".

### Agent prompt — Phase E

~~~text
Read AGENTS.md, docs/PROJECT_SPEC_V2.md §1, §4 (ADR-010) and §E. Execute Phase E at the chosen level.
Planning mode first.

E1 Live demo hardening (L1): per-IP and per-identity rate limits, daily spend kill switch (Vertex + GPU),
   demo identities only, uptime check, a /status page, privacy notice and AI-generated-content notice,
   a 2-minute demo video script (the owner records it).
E2 Onboarding kit (L2) in onboarding/: CLI + admin UI to create a tenant, map roles, upload documents
   (PDF/DOCX/HTML/MD) with ACLs, and ONE connector (a GCS/S3 bucket prefix or a URL list with robots.txt
   respect); PII scan; ingestion report; time-to-first-answer measured. Runbook docs/runbooks/onboard_customer.md.
   HUMAN gate E2-timing: the owner onboards a fresh demo tenant from a folder of ~100 documents following only the
   runbook and records the wall-clock time and friction points.
E3 Eval-on-your-data report (L2): from a tenant's documents, bootstrap typed-fact questions (with the uniqueness
   checker), HUMAN review of a 30-item sample, run the evaluation, and generate an HTML/PDF report: quality,
   coverage, risk–coverage curve, failure examples, cost forecast at the customer's expected volume, and a
   recommended configuration (hosted vs cascade).
E4 Feedback loop (L2): thumbs up/down + reason in the UI → feedback table (tenant-scoped, RLS) → triage CLI for the
   owner → accepted items become regression tests in the nightly eval; dashboard per tenant (quality, cost,
   latency, abstention reasons) from OTel metrics.
L3 (only if chosen): 3–5 real pilot users with written consent and a privacy note, 2–3 weeks of use, weekly
   feedback calls (notes by the owner), and a case study (problem, setup, measured before/after, lessons).

ACCEPTANCE (L2)
  E-A1 Hardened live demo; spend kill switch tested.
  E-A2 Onboarding runbook timed by the owner (human gate record); connector + PII scan tests.
  E-A3 Eval-on-your-data report generated for one demo tenant with human-reviewed sample.
  E-A4 Feedback → regression-test loop demonstrated end to end.
~~~

---

# PART 9 · PHASE F — PUBLISH, PACKAGE, APPLY (§F)

### Agent prompt — Phase F

~~~text
Read AGENTS.md, docs/PROJECT_SPEC_V2.md §10–§12 and §F. Execute Phase F ONLY. Planning mode first.

F1 Technical report docs/tech_report.md (≈ 4,000–6,000 words) → blog-ready Markdown: problem; the audit and
   what it changed; data and benchmark design (live split, uniqueness, contamination); environment and reward
   (with the hacking audit); training results; serving Pareto and the cascade; product and onboarding results;
   limitations; reproduction. Every number src-tagged; counterweight lint clean.
F2 Releases: HF model + dataset cards final; Environments Hub entry; GitHub release v2.5 with CHANGELOG.
F3 README final; BENCHMARKS final; resume bullets per track (§11) with src tags, then the clean copy;
   interview_defense v3 (§12); the 3-minute demo script.
F4 HUMAN gate F-review: one outside reviewer reads the README + tech report (or watches the demo) and their
   feedback is recorded verbatim with permission in docs/reviews/.
F5 Final gate: all lints blocking and green; parity verified on the deployed service; tag v2.5.
~~~

**Your applications checklist (after F).**
- Anthropic Fellows, if you are eligible on work authorisation. Check the current posting and deadline for the January 2027 cohort.
- Google DeepMind post-training Research Engineer roles that state about 2 years of experience.
- NVIDIA new-college-grad inference roles, if they fit your profile.
- RL-data and post-training roles at Scale AI and Cursor.
- Applied AI / FDE roles at AI-native companies.

Lead with the tech report link and the live demo.

---

# PART 10 · BUDGET PLAN FOR THE $300 CREDIT (§10)

**Recommended plan (B + C-L2 + D-L2 + E-L2).** Prices are December 2026 Spot list prices, including a VM-overhead allowance. Re-check each price in the job card before launching.

| Item | Where | Hours / units | Estimate | Paid by |
|---|---|---|---|---|
| Vertex AI Gemini eval passes and judges (Z–F) | Vertex AI | ~20–40 passes | $20–40 | credit (verify) |
| Weekly live-split job + leaderboard (hosted) | Cloud Run Job + Vertex | 8–10 weeks | $5–15 | credit |
| Open-model leaderboard serving | g2-standard-8 Spot (L4) | 10–15 h | $5–8 | credit |
| GRPO timing pilot | A100-80GB or H100 Spot | ≤ 2 h | $5–8 | credit |
| GRPO main run + 3 ablations | A100-80GB Spot (≈ $2.0–2.4/h all-in) or H100 Spot (≈ $3.0–3.6/h all-in) | 60–100 h (A100) or 45–70 h (H100) | $150–230 | credit (hard stop $230) |
| Serving Pareto (vLLM + SGLang, BF16/FP8) | L4 Spot | 15–25 h | $6–12 | credit |
| H100 serving comparison | H100 Spot | 4–6 h | $15–22 | credit |
| Cloud Run L4 endpoint (trials + demo) | Cloud Run GPU, scale to zero (≈ $1.0–1.5/active hour incl. CPU/RAM) | 5–15 active h | $5–20 | credit |
| API, MCP, ingest on Cloud Run (CPU) | Cloud Run | demo traffic | $0–5 | free tier |
| Disks, GCS checkpoints, Artifact Registry | GCE/GCS/AR | ~100–200 GB-month | $5–15 | credit |
| Neon Postgres, Upstash Redis | external | free tiers | $0–10/month | cash (if you outgrow free tiers) |
| **Total** | | | **≈ $215–380** | **credit ≈ $215–300 + cash buffer ≈ $50–100** |

**Hard-stop rules.** These are written into ADR-010 and enforced by `/cost-check`:

- Training may spend at most **$230 of credit** in total.
- If the pilot forecast exceeds that, shorten sequences, reduce the group size, or move training to a cash marketplace GPU.
- Any single GPU job is capped at `BUDGET_MAX_SINGLE_JOB`.
- No GPU resource stays up after its job: auto-shutdown is mandatory and checked in the job card.

---

# PART 11 · RESUME BULLET TEMPLATES BY TRACK (§11)

⟦…⟧ placeholders are filled with src-tagged values in Z8 (v2.0-base claims) and in F3 (final claims). Use only the bullets whose evidence exists.

**Shared / any role**

- Audited my own agentic RAG system and found that the evaluation overstated quality: agent-generated judge labels with 48/50 held-out leakage, a templated corpus, and benchmarks run on a configuration that wasn't deployed. Rebuilt it with ⟦n⟧ human labels (κ ⟦k⟧), a uniqueness-checked ⟦n⟧-item golden set and config-hash parity; measured answer correctness moved from ⟦v1 value⟧ to ⟦v2.0-base value⟧ at ⟦coverage⟧ coverage.

**Research Engineer**

- Built and published a verifiable RL environment over live GDELT events (⟦n⟧ typed tasks across ⟦k⟧ families, weekly post-cutoff splits, sandboxed SQL/Python tool); reward pre-audit showed all ⟦m⟧ degenerate policies scoring below an honest policy.
- Post-trained ⟦model⟧ with LoRA GRPO on one ⟦GPU⟧ (⟦h⟧ GPU-hours, $⟦cost⟧), raising exact correctness on a post-cutoff test set from ⟦a⟧ to ⟦b⟧ (95% CI ⟦ci⟧) at ⟦coverage⟧ coverage. A human audit of ⟦n⟧ high-reward rollouts found ⟦k⟧ reward-hacking patterns, which were patched and documented.

**Inference / AI Systems**

- Benchmarked vLLM vs SGLang (BF16/FP8, prefix caching, constrained decoding) on real RAG workloads on L4 and H100: ⟦x⟧ tok/s at ⟦p95⟧ ms p95 and $⟦c⟧/1M tokens for the best configuration, with no correctness loss beyond the CI.
- Shipped a verifier-gated model cascade (self-hosted ⟦model⟧ first, hosted fallback on verifier failure) that cut cost per correct answer by ⟦rel⟧ at equal correctness (paired CI ⟦ci⟧), served from a scale-to-zero Cloud Run L4 endpoint (cold start ⟦s⟧ s).

**Applied AI / FDE**

- Delivered a live, permission-aware event-intelligence agent (⟦n⟧ tenants, three roles, 0 leaks across ⟦n⟧ canary probes) with a tenant onboarding kit that took a new tenant from documents to first cited answer in ⟦t⟧ minutes.
- Built an "eval on your data" report and a feedback-to-regression-test loop that turned ⟦n⟧ user flags into ⟦k⟧ fixes, improving ⟦metric⟧ from ⟦a⟧ to ⟦b⟧.

**Honesty rules (unchanged, plus).** Name the benchmark, n, split and CI. Say "on our live GDELT benchmark at identical context", never "beats Gemini". Say "demo tenants" for synthetic data. Never cite a perfect score without n and what it does not measure.

---

# PART 12 · INTERVIEW PREPARATION BY TRACK (§12)

**Shared**

1. "Tell me about a time your metrics were wrong." Use the audit story: what you found, how you proved it, what you rebuilt, and the before/after numbers.
2. "How do you know your judge is right?" Human labels, κ, held-out TPR/TNR, Rogan–Gladen, and re-validation after the system changed.
3. "How do you avoid benchmark contamination?" Post-cutoff live splits, time-split data, frozen windows, published split dates.

**Research Engineer**

4. "Why GRPO and not DPO or PPO?" Verifiable rewards, no critic model, and the memory and cost on one GPU.
5. "What reward hacks did you see, and how did you fix them?" Use your audit table.
6. "What would you change with 10× compute?" Multi-turn agentic RL, larger groups, curriculum, better process rewards.

**Inference / AI Systems**

7. "Why did FP8 help or not help here?" Prefill vs decode share in your workload, the memory-bound decode phase, KV cache headroom.
8. "Explain prefix caching and when it fails." Shared prefixes, cache eviction, ordering of retrieved chunks.
9. "Design the cascade's routing signal." Verifier outputs, confidence calibration, cost per correct, failure modes.

**Applied AI / FDE**

10. "A customer says the answers are wrong. What do you do in week 1?" Trace review, an eval on their data, permission mapping, quick wins vs roadmap, a feedback loop.
11. "How do you onboard a customer with strict data rules?" Tenant isolation, RLS, deletion, audit, PII, data residency options.
12. "What did your pilot users teach you?" Use the case study.

---

# PART 13 · TROUBLESHOOTING ADDITIONS (§13)

| Symptom | Likely cause | Fix |
|---|---|---|
| GPU quota request denied or pending | New account, or Spot capacity limits | Use Cloud Run L4 (no quota request) for serving; try another region; use a marketplace GPU (cash) for training |
| Spot VM pre-empted mid-training | Normal Spot behaviour | Checkpoints every N steps to GCS + auto-resume startup script; count pre-emptions in the job card |
| vLLM out of memory on L4 (24 GB) | 8B BF16 weights leave little KV-cache room | Lower `max_model_len`, set `gpu_memory_utilization`, use FP8 weights/KV cache, reduce max concurrency |
| GRPO reward flat after 300+ steps | Task too hard, reward too sparse, KL too high, completion length too short | Add an easier curriculum slice, check reward variance within groups, lower KL, verify the reward on known-good answers |
| Reward rises but DEV correctness falls | Reward hacking | Pause; run the human rollout audit; patch the reward; add a degenerate-policy test |
| FP8 lowers correctness | Quantisation sensitivity | Keep BF16 for generation quality; report both; try FP8 KV cache only |
| Cloud Run GPU cold start too slow | Weights downloaded at start | Bake weights or stream from GCS; keep the model small; accept scale-to-zero latency and disclose it |
| Neon free tier full | 1 GB per-project limit (writes that would grow storage fail) | halfvec, a rolling 14-day window for the demo, prune oldest cards at the 80% alarm, or Neon Launch ($0.35/GB-month storage) |
| Vertex 429 / quota errors during evals | Per-minute quotas | Backoff, lower concurrency, batch evaluation, request quota |
| Credit not applied to Gemini calls | Calls going through AI Studio | Switch `LLM_PROVIDER=vertex`; confirm in the billing report |
| `verifiers` / TRL API differs from the spec | Fast-moving libraries | Agent records the installed version and the deviation in docs/deviations.md before adapting |

---

# APPENDIX · SOURCES CHECKED FOR THIS REVISION (13 December 2026)

- Google Cloud Free Trial documentation (credit cannot pay for Gemini Developer API / AI Studio; no GPUs on Free Trial VMs; remaining credit kept after upgrading to a paid account, used within the original 90 days): https://docs.cloud.google.com/free and https://docs.cloud.google.com/free/docs/free-cloud-features
- Compute Engine Spot GPU prices (H100 A3-High ≈ $2.591, A100 80 GB ≈ $1.8069, A100 40 GB ≈ $1.3193, L4 ≈ $0.2231 per GPU-hour): https://cloud.google.com/spot-vms/pricing
- Cloud Run pricing (L4 GPU without zonal redundancy $0.0001867 per second): https://cloud.google.com/run/pricing ; Cloud Run GPU configuration: https://docs.cloud.google.com/run/docs/configuring/services/gpu ; Cloud Run GPU GA announcement (L4 available without a quota request): https://cloud.google.com/blog/products/serverless/cloud-run-gpus-are-now-generally-available
- Neon plans (Free plan: 1 GB storage per project, up from 0.5 GB on 2 Oct 2026): https://neon.com/docs/introduction/plans and https://neon.com/docs/changelog/2026-10-02
- Gemini API Additional Terms of Service (no use of the Services to develop competing models): https://ai.google.dev/gemini-api/terms
- The December 2026 research report in this conversation (hiring signals, marketplace GPU prices, GRPO compute estimates, Neon/Upstash/Modal pricing) and `docs/AUDIT_v2.md` (code audit of `main@c8ecd66`).

Fast-moving items (model IDs, library APIs, prices, quota rules) are verified by the agent at the phase that uses them and recorded in `docs/deviations.md`.
