# HUMAN gate E-review — Onboarding Timing, 30-Item Sample Review & Demo Recording

- **Phase / step:** `E1`–`E3` / `E-review` (`docs/PROJECT_SPEC_V2.md §E`, `AGENTS.md §8 H1`)
- **Why a human must do this:** Under `AGENTS.md §8 H1`, the owner must time the real customer onboarding walkthrough (`E2-timing`), review the `30`-item bootstrapped customer evaluation sample (`E3`), and record the `2`-minute product walkthrough video (`E1`).
- **Staged `$0` Deliverables Ready:**
  - Live demo hardening (`ScopedTokenBucket` IP/identity, `DailySpendKillSwitch`, `/status`, `/status/page`, notices): [`src/gdelt_intel/api/rate_limit.py`](../../src/gdelt_intel/api/rate_limit.py), [`src/gdelt_intel/api/main.py`](../../src/gdelt_intel/api/main.py), [`web/index.html`](../../web/index.html)
  - Customer onboarding CLI, parsers, robots connector & runbook: [`onboarding/`](../../onboarding/cli.py), [`docs/runbooks/onboard_customer.md`](../runbooks/onboard_customer.md)
  - Synthetic `demo_fintech` onboarding & E3 report outputs (`offline_simulation: true`): [`reports/onboarding/e2_demo_onboarding_report.json`](../../reports/onboarding/e2_demo_onboarding_report.json), [`reports/onboarding/e3_demo_tenant_report.json`](../../reports/onboarding/e3_demo_tenant_report.json), [`reports/onboarding/e3_demo_tenant_report.html`](../../reports/onboarding/e3_demo_tenant_report.html), [`evals/_agent_drafts/e3_tenant_eval_sample.jsonl`](../../evals/_agent_drafts/e3_tenant_eval_sample.jsonl)
  - Tenant-scoped RLS feedback loop, triage CLI & regression JSONL: [`src/gdelt_intel/api/feedback.py`](../../src/gdelt_intel/api/feedback.py), [`onboarding/feedback_triage.py`](../../onboarding/feedback_triage.py), [`reports/onboarding/e4_feedback_loop_demo.json`](../../reports/onboarding/e4_feedback_loop_demo.json), [`evals/datasets/feedback_regressions.jsonl`](../../evals/datasets/feedback_regressions.jsonl)
- **What to Inspect & Complete:**
  1. **`E2-timing`:** Prepare a ~100-document customer test folder and follow [`docs/runbooks/onboard_customer.md`](../runbooks/onboard_customer.md) end-to-end; record wall-clock minutes and friction notes in the runbook.
  2. **`E3` 30-item human review:** Inspect [`evals/_agent_drafts/e3_tenant_eval_sample.jsonl`](../../evals/_agent_drafts/e3_tenant_eval_sample.jsonl) (`30` items, currently `label_source: ""`) and mark reviewed rows with `"label_source": "human:<your-id>"` before sharing externally.
  3. **`E1` demo video:** Record the 2-minute walkthrough using [`docs/demo_video_script_2min.md`](../demo_video_script_2min.md).
  4. Update `Status:` below to `done (<YYYY-MM-DD>, <your-id>)`.
- **Status:** waiting
