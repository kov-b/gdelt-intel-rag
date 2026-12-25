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
- **Managed GCP Verification & Teardown Record (`2026-12-25`, Option A):**
  - Applied full Terraform stack in `gen-lang-client-0524487169` (`us-central1`): Cloud SQL PG16 (`db-f1-micro`, `ENTERPRISE`, private VPC, `max_connections = 100`), Memorystore Redis (`1 GB` Basic, TLS+AUTH), Artifact Registry (`linux/amd64` slim image), 10 Secret Manager secrets, 4 service accounts, WIF pool, Cloud Run `api` (`min=0`) + IAM-only `mcp` (`min=0`, `api-sa` invoker only, zero `allUsers`), Cloud Run Jobs (`migrate` `0001`–`0012`, `seed` `--max-events 150 --hours 6` at `2 vCPU / 4Gi`, `ingest`), and Cloud Scheduler.
  - **Live `/parity-check`:** `PASS` (`local == eval == deployed /version` `config_hash = 75b082a75638d290a5c2d6ba525f40a6cc6aee91c52571defffd1738444b79cd`, `reports/parity/parity_20261225T024232Z.json`).
  - **Live `scripts/cloud_smoke.py`:** `passed = true` (`reports/deploy/cloud_smoke_20261225T024312Z.json`): `/health` `postgres: ok` + `redis: ok`, `4/4` ES256 JWT identities, `0` canary leaks (`beta_bank:analyst` abstained on `acme_corp` canary), `AG-UI` SSE stream (`36` events, `RUN_STARTED`/`RUN_FINISHED`), public MCP HTTP `403` blocked, `5/5` warm queries (`0` errors, `p50` `3436.88 ms`, `p95` `3607.98 ms`).
  - **Live `10×` Genuine `0→1` Cloud Run Cold Starts:** `reports/deploy/cloud_run_cold_starts_20261225T025243Z.json` (`--no-deploy-health-check --no-traffic` tagged revisions): `p50` `21099.1 ms`, `p95` `21784.76 ms`, `min` `16666.45 ms`, `max` `22298.97 ms`.
  - **Real Production Bugs Caught & Backported:** `.dockerignore`/`Dockerfile` missing `data/tenant_docs` for seed job; `database.tf` `edition = "ENTERPRISE"` (`hashicorp/google` v6 default rejected `db-f1-micro`) and `max_connections = "100"` (default `25` starved rolling Cloud Run revisions); `iam.tf` and `artifact_registry.tf` static-key `for_each` maps (fixing `Invalid for_each argument` on fresh plans/partial destroys); `cloud_run.tf` Secret Manager/AR IAM `depends_on`, `seed`/`ingest` `2 vCPU / 4Gi` (ONNX OOM at `2Gi`), IAM-only `mcp` ingress under `$0`-NAT `PRIVATE_RANGES_ONLY`, and `SELF_HOSTED_MODEL`/`SEMANTIC_CACHE_ENABLED` parity env vars; `CLOUD_RUN_ID_TOKEN` `X-Serverless-Authorization` support in `scripts/cloud_smoke.py` and `scripts/parity_check.py`.
  - **Immediate Teardown:** Full `terraform destroy` executed immediately afterward (`0` Cloud Run services/jobs, `0` Cloud SQL, `0` Memorystore, `0` Artifact Registry repos, `0` secrets, `0` VMs/disks, `$0.00/mo` recurring).
- **Status:** done (2026-12-25, kov — managed GCP Cloud SQL + Memorystore + Cloud Run `api`/`mcp`/`migrate`/`seed` verified live via `/parity-check`, `cloud_smoke.py`, and `10x` cold starts, then torn down cleanly to `$0/mo`; optional always-on `$0/mo` public URL awaits Neon + Upstash if desired later)
