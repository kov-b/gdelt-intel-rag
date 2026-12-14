# 2-Minute Live Demo Script (`E1`)

Owner narrates and records this 120-second screen walkthrough against the running local API + UI (`/ui` and `/status/page`).

## Scene 1 (0:00–0:20) — Operational Hardening & Compliance Notices (`/status/page`)
- Open `http://127.0.0.1:8000/status/page`.
- Show Postgres/Redis dependency health (`ok`), build version + `config_hash` parity, daily spend kill-switch state, and the Privacy & AI-Generated Content notices.

## Scene 2 (0:20–0:55) — Grounded Streaming Intelligence & Citations (`/ui`)
- Switch to `http://127.0.0.1:8000/ui`.
- Highlight the visible Privacy + AI-Generated Content banner and `/status/page` link.
- Select `acme_corp / analyst`, ask a GDELT + tenant policy question, and click **Ask (Stream)**.
- Point out AG-UI verification steps (`STEP_STARTED` / `TOOL_CALL_*` -> `TEXT_MESSAGE_CONTENT` only after verification) and click through the numbered Authorized Citations.

## Scene 3 (0:55–1:25) — Cross-Tenant RBAC Enforcement (`RBAC Demo`)
- Click **RBAC Demo** to compare `acme_corp / analyst` against `beta_bank / restricted` on restricted policy probes.
- Show clean abstention for unauthorized tenant/clearance pairs alongside cited retrieval for authorized clearance.

## Scene 4 (1:25–2:00) — Feedback Loop & Customer Onboarding Value
- Select a `reason_category` under the Verified Response panel and submit **Thumbs Down** / **Thumbs Up** (`POST /feedback`).
- Briefly open `reports/onboarding/e3_demo_tenant_report.html` showing exact accuracy vs `$/1K` savings (`always_hosted` vs `verifier_cascade`) and risk-coverage curve.
