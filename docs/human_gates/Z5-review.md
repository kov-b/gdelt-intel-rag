# HUMAN gate Z5-review — Blind Human Review of Golden Set `v2.0.0` Candidates
- **Phase / step:** `Z5.7` (`docs/PROJECT_SPEC_V2.md §1.5.2`, `§Z5.7`, `AGENTS.md §8 H1`)
- **Why a human must do this:** Golden evaluation benchmarks cannot be self-certified by an LLM or agent. Under `AGENTS.md §8 H1`, an AI agent drafts `golden_v2_candidates.jsonl` in `evals/_agent_drafts/`, and only a human reviewer running `evals/review_cli.py --v2-review` blindly against source evidence (never seeing system answers) may stamp `label_source: "human:<id>"` and promote `evals/datasets/golden_v2.0.0/`.
- **What to do:**
  1. Ensure no agent process modifies `evals/datasets/golden_v2.0.0/` prior to completion of this gate.
  2. Run the blind human review CLI (`evals/review_cli.py --v2-review`) with your real reviewer identifier (`--reviewer human:<your-id>`).
  3. Inspect and judge all **80** mandatory `test` critical items (30 `unanswerable` + 20 `false_premise` + 20 `cross_tenant_rbac` + 10 `cross_role_rbac`) plus **>= 30** stratified answerable `test` items (`>= 110` items total, randomized and blind to any system outputs):
     - `[a]` Accept item as written (`review_status="accepted"`).
     - `[e]` Edit question wording or expected behavior if ambiguous (`review_status="edited"`).
     - `[r]` Reject bad/ambiguous/leaky items (`review_status="rejected"`).
     - `[q]` Save incremental progress to `evals/_agent_drafts/golden_v2_review_progress.jsonl` and resume later.
  4. Once the required quota (`80` critical `test` + `>= 30` answerable `test`) is reached, the CLI validates zero document overlap and promotes `dev.jsonl`, `test.jsonl`, and `manifest.json` to `evals/datasets/golden_v2.0.0/` and writes `reports/dataset_review/golden_v2_review.json` with `label_source: "human:<your-id>"`.
  5. Update this file's status line to `done (<YYYY-MM-DD>, <your-id>)` and confirm `HUMAN gate Z5-review done` before Phase Z6 (`label_cli v2`) begins.
- **Command / tool:**
  `PYTHONPATH=. uv run --no-sync python evals/review_cli.py --v2-review --candidates evals/_agent_drafts/golden_v2_candidates.jsonl --out-dir evals/datasets/golden_v2.0.0 --reviewer human:<your-id> --report reports/dataset_review/golden_v2_review.json --min-review 110`
- **Inputs (exports):**
  - `evals/_agent_drafts/golden_v2_candidates.jsonl` (`450` draft items: `150` `dev` / `300` `test`, `review_status="pending"`, `label_source=""`)
  - `reports/dataset_review/golden_v2_uniqueness_log.json`
- **Outputs expected:**
  - `evals/datasets/golden_v2.0.0/{dev.jsonl,test.jsonl,manifest.json}`
  - `reports/dataset_review/golden_v2_review.json` with `label_source: "human:<your-id>"`
- **Estimated time:** ~35–50 minutes (progress saves incrementally after each session)
- **Definition of done:** All 80 critical `test` items (`unanswerable`, `false_premise`, `cross_tenant_rbac`, `cross_role_rbac`) plus `>= 30` answerable `test` items have human decisions recorded with `label_source: "human:<your-id>"`, zero `dev`/`test` `gold_doc_ids` overlap, and `evals/datasets/golden_v2.0.0/manifest.json` exists.
- **Status:** waiting
