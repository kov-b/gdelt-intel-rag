# HUMAN gate Z4-deploy — Free-Tier Neon + Upstash + Cloud Run Deployment & Vertex Smoke
- **Phase / step:** `Z4.4` (`docs/PROJECT_SPEC_V2.md §Z4.4`, `§Z4.5`, `AGENTS.md §8 C1`)
- **Why a human must do this:** Provisioning external Neon/Upstash accounts, populating GCP Secret Manager credentials, activating GCP credit/billing (`Z0-cloud`), running `terraform apply`, and executing one live Vertex AI call require owner credentials and cloud spend authorization. Under the owner's `$0` free plan, if `$300` GCP credit activation is deferred to Phase B, leave this gate `waiting` (code/IaC ready) until ready to deploy.
- **What to do:**
  1. Ensure `HUMAN gate Z0-cloud` (`docs/human_gates/Z0-cloud.md`) is completed (Vertex AI API enabled + credit billing verified).
  2. **Create Neon PostgreSQL (`1 GB` Free Tier):**
     - Enable `pgvector` extension, run migrations `0001`–`0010` via `python -m gdelt_intel.db.migrate --target live` against the owner DSN, and create the least-privilege DB URLs (`reader`, `writer`, `owner`, `checkpoint`, `auditor`, `maint`).
  3. **Create Upstash Redis (Free Tier):**
     - Copy the `rediss://` TLS URL.
  4. **Build & Push Container Image + Populate Secrets:**
     - Push `gdelt-intel-rag:v2.0-z4` to Artifact Registry (`${region}-docker.pkg.dev/${project_id}/gdelt-intel-repo/gdelt-intel-rag:v2.0-z4`).
     - Copy `infra/terraform/terraform.tfvars.free_tier.example` to a local untracked `terraform.tfvars` (`project_id`, `image_uri`), then apply Terraform:
       - `cd infra/terraform && terraform init && terraform plan -var-file=terraform.tfvars.free_tier.example`
       - Review plan, then run `terraform apply -var-file=terraform.tfvars.free_tier.example`.
     - Populate Secret Manager versions (`database-url-*`, `redis-url`, `jwt-private-key`, `jwt-jwks`) out-of-band via `gcloud secrets versions add`.
  5. **Run Seed Job & Vertex Smoke Check:**
     - Run Cloud Run job `gdelt-intel-seed` (`ingest seed-demo`) to load demo tenant docs and a bounded `24h` GDELT slice (`<= 1,500` events, guarded by `DB_STORAGE_LIMIT_MB=1024`).
     - Run `PYTHONPATH=. uv run --no-sync python scripts/vertex_smoke.py` (without `--dry-run`) and record `reports/deploy/vertex_smoke_<ts>.json`.
  6. **Reply with deployed `api_service_url`:**
     - Once deployed, share `terraform output -raw api_service_url` so the agent runs `scripts/cloud_smoke.py --api-url <URL>`, `scripts/parity_check.py --results <eval_json> --url <URL>`, and `10x` cold-start measurements before updating `README.md`.
- **Command / tool:**
  - `cd infra/terraform && terraform plan -var-file=terraform.tfvars.free_tier.example`
  - `PYTHONPATH=. uv run --no-sync python scripts/vertex_smoke.py`
  - `PYTHONPATH=. uv run --no-sync python scripts/cloud_smoke.py --api-url <API_URL>`
  - `PYTHONPATH=. uv run --no-sync python scripts/parity_check.py --results <EVAL_JSON> --url <API_URL>`
- **Inputs (exports):**
  - `infra/terraform/terraform.tfvars.free_tier.example`
  - `reports/cost/z4_free_tier_deploy_20261214T031000Z.json`
- **Outputs expected:**
  - `reports/deploy/vertex_smoke_<ts>.json` (live mode `"PASS"`)
  - `reports/deploy/cloud_smoke_<ts>.json` (`passed=true`) and `reports/parity/parity_<ts>.json` (`status=PASS`)
  - Updated `docs/human_gates/Z4-deploy.md` status (`done (YYYY-MM-DD, owner)`) and `README.md` live URL only after smoke + parity pass (`Z4-A3`)
- **Estimated time:** ~30–45 minutes
- **Definition of done:** Live URL responds `200` on `/health` and `/version`, parity check passes against `/version`, Vertex smoke passes (`~$0.00`), and 10 cold starts are recorded.
- **Status:** pending Neon + Upstash (`Z0-cloud` & live Vertex `global` smoke done 2026-12-24; `reports/deploy/vertex_smoke_20261224T052517Z.json`; `terraform.tfvars.free_tier.example` updated to `vertex_location = "global"` — ready to apply once Neon + Upstash URLs are created)
