# ADR-017: Live Demo Hardening, Customer Onboarding Kit, and RLS Feedback Loop

- **Status:** Accepted (`Phase E`, `2026-12-14`)
- **Context:** Phase E (`docs/PROJECT_SPEC_V2.md §E`) hardens the live FastAPI gateway for multi-tenant public/pilot demos (`E1`) and equips Forward-Deployed workflows (`E2`–`E4`) with multi-format ingestion, PII screening, automated "Eval on Your Data" deliverables, and a tenant-isolated feedback-to-regression loop.

## Decisions

1. **Multi-Layer Rate Limiting, Spend Kill Switch & Operational `/status` (`E1`):**
   - `ScopedTokenBucket` (`src/gdelt_intel/api/rate_limit.py`) reuses the Redis Lua token bucket with strict in-memory (`limit // 4`) fallback across tenant (`api_tenant`), client IP (`api_ip` via `extract_client_ip`), and authenticated identity (`api_identity`).
   - `DailySpendKillSwitch` tracks UTC-day realized cost (`daily_spend:v1:<YYYY-MM-DD>`) via Redis `INCRBYFLOAT` with in-memory fallback and returns HTTP `503` when `api_daily_spend_limit_usd > 0` and daily spend reaches the configured cap.
   - `GET /status` and escaped HTML `GET /status/page` surface Postgres/Redis dependency health, active `config_hash`, spend kill-switch state, and mandatory privacy and AI-generated content notices (`web/index.html` links `/status/page` directly).

2. **Pure-Python Multi-Format Onboarding & Robots-Respecting Connector (`E2`):**
   - `onboarding/parsers.py` extracts normalized text from `.md`, `.txt`, `.html`/`.htm`, `.docx` (`word/document.xml`), and `.pdf` (uncompressed and zlib `FlateDecode` streams) without adding heavyweight native OCR dependencies.
   - `onboarding/connector.py` implements SSRF-checked URL fetching (`is_safe_public_url`) with per-origin `robots.txt` enforcement (`RobotsRespectingUrlConnector`) and deterministic folder-to-role ACL mapping (`discover_folder_documents`).
   - `onboarding/kit.py` wraps `upload_tenant_document` (`flag`/`redact`/`reject` PII policies), updates `tenants.role_map` (`db/migrations/0012_feedback_and_tenants.sql`), and measures `time_to_first_answer_ms` with a scoped Postgres RLS chunk verification query.

3. **Eval-on-Your-Data Report & Pending Human Review Draft (`E3`):**
   - `onboarding/eval_report.py` bootstraps typed policy threshold, SLA, audit control ID, unanswerable, and RBAC probe questions with token-Jaccard deduplication, exports a `30`-item pending draft JSONL (`evals/_agent_drafts/e3_tenant_eval_sample.jsonl`, `label_source=""` per `H1`), and generates paired JSON + HTML/SVG deliverables (`reports/onboarding/e3_demo_tenant_report.{json,html}`).

4. **Strict RLS Feedback Loop & Regression Promotion (`E4`):**
   - Migration `0012_feedback_and_tenants.sql` creates `feedback` with `ENABLE` + `FORCE ROW LEVEL SECURITY` scoped by `app.tenant_id`.
   - `POST /feedback`, `GET /feedback` (wrapped in `tenant_tx`), and `GET /admin/tenants/{tenant_id}/dashboard` (`src/gdelt_intel/api/feedback.py`) isolate feedback per tenant and expose low-cardinality Prometheus metric `gdelt_feedback_events_total`.
   - `onboarding/feedback_triage.py` triages items into `accepted_regression` and exports deterministic regression cases (`evals/datasets/feedback_regressions.jsonl`).

## Consequences
- **Synthetic Demo vs Owner Sign-Off:** All Phase E components run end-to-end against local PostgreSQL + Redis at `$0` cloud spend using synthetic tenant `demo_fintech`; owner walkthrough timing (`E2-timing`), `30`-item draft verification (`E3`), and 2-minute demo video recording (`E1`) stay gated at `HUMAN gate E-review`.
