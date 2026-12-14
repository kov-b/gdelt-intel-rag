# Customer Onboarding Runbook (`onboard_customer.md`)

Follow this runbook during [`HUMAN gate E-review`](../human_gates/E-review.md) (`E2-timing`) to take a new customer from a raw document folder (PDF / DOCX / HTML / MD) and optional URL list to ACL-enforced retrieval, an "Eval on Your Data" report, and active feedback triage.

## Prerequisites
- PostgreSQL running with migration `0012_feedback_and_tenants.sql` applied (`python -m gdelt_intel.db.migrate`).
- Redis running cleanly (`docker compose up -d redis` or local service).
- Local virtualenv activated (`.venv/bin/python`).

## Folder Structure & ACL Mapping Convention
Organize customer source files under role-named subdirectories:
- `<customer_dir>/public/` -> `access_role = "public"`
- `<customer_dir>/analyst/` -> `access_role = "analyst"`
- `<customer_dir>/restricted/` -> `access_role = "restricted"`

Supported extensions: `.md`, `.markdown`, `.txt`, `.html`, `.htm`, `.docx`, `.pdf`.

## Step 1: Create Tenant & Ingest with PII Screening
1. Register tenant metadata (`display_name` + default role map):
   ```bash
   PYTHONPATH=.:src:onboarding .venv/bin/python -m onboarding.cli create-tenant \
     --tenant-id <tenant_id> \
     --display-name "<Customer Name>"
   ```
2. Preview parsing & PII detections offline (`--dry-run`, zero database writes):
   ```bash
   PYTHONPATH=.:src:onboarding .venv/bin/python -m onboarding.cli ingest \
     --tenant-id <tenant_id> \
     --display-name "<Customer Name>" \
     --source-dir <customer_dir> \
     --pii-policy redact \
     --dry-run \
     --out-json reports/onboarding/<tenant_id>_dryrun.json
   ```
3. Run live Postgres ingestion & measure `time_to_first_answer_ms`:
   ```bash
   PYTHONPATH=.:src:onboarding .venv/bin/python -m onboarding.cli ingest \
     --tenant-id <tenant_id> \
     --display-name "<Customer Name>" \
     --source-dir <customer_dir> \
     --pii-policy redact \
     --out-json reports/onboarding/<tenant_id>_onboarding.json
   ```

## Step 2: Generate "Eval on Your Data" Report & Review Sample
1. Bootstrap unique typed-fact, unanswerable, and RBAC questions, export the `30`-item human review draft, and build HTML/JSON deliverables:
   ```bash
   PYTHONPATH=.:src:onboarding .venv/bin/python -m onboarding.cli eval-report \
     --tenant-id <tenant_id> \
     --display-name "<Customer Name>" \
     --source-dir <customer_dir> \
     --monthly-queries 50000 \
     --out-json reports/onboarding/<tenant_id>_eval.json \
     --out-html reports/onboarding/<tenant_id>_eval.html \
     --sample-jsonl evals/_agent_drafts/<tenant_id>_sample.jsonl
   ```
2. Open the HTML deliverable (`reports/onboarding/<tenant_id>_eval.html`) to inspect exact accuracy, risk-coverage SVG curve, monthly cost forecast, and recommended configuration (`verifier_cascade` vs `always_hosted`).

## Step 3: Triage Tenant Feedback Into Regression Tests
```bash
PYTHONPATH=.:src:onboarding .venv/bin/python -m onboarding.feedback_triage list --tenant-id <tenant_id> --status open
PYTHONPATH=.:src:onboarding .venv/bin/python -m onboarding.feedback_triage triage \
  --feedback-id <uuid> \
  --status accepted_regression \
  --reviewer "human:<your-id>" \
  --notes "<root-cause summary>"
PYTHONPATH=.:src:onboarding .venv/bin/python -m onboarding.feedback_triage export-regressions \
  --out-jsonl evals/datasets/feedback_regressions.jsonl
```

## Timing & Friction Log (Owner Completes During `E2-timing`)
- **Start / End UTC:** `<pending owner walkthrough>`
- **Wall-clock elapsed (minutes):** `<pending>`
- **Friction points noted:** `<pending>`
