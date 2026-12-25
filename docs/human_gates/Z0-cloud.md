# HUMAN gate Z0-cloud — Google Cloud Credit Budgets, Paid Upgrade, GPU Quotas & Vertex AI Test Call
- **Phase / step:** `Z0.5` (`docs/PROJECT_SPEC_V2.md §0.5`, `§1.5.1`, `§Z0.5`)
- **Why a human must do this:** Billing budgets, credit expiry verification, upgrading a GCP billing account to Paid, requesting GPU quotas in IAM & Admin, and running an initial credit-covered Vertex AI call require owner Google Cloud Console credentials and involve billing/quota configuration (`AGENTS.md §8 C1`).
- **What to do:**
  1. **Billing -> Budgets & alerts:** Create a `$300` budget with alerts at `25%`, `50%`, `75%`, `90%`, and `100%`, plus a second `$20` "cash" budget alert.
  2. **Billing -> Credits:** Note the exact `$300` Free Trial credit expiry date and report it back so it is recorded in `docs/progress.md`.
  3. **Upgrade billing account to Paid:** Your remaining `$300` credit carries over and lifts the Free Trial restriction on Compute Engine GPUs; spending beyond the credit hits the card, guarded by your budget alerts.
  4. **IAM & Admin -> Quotas:** Request `GPUS_ALL_REGIONS = 1` and one Spot GPU quota in one region (e.g. `PREEMPTIBLE_NVIDIA_A100_80GB_GPUS = 1` or `PREEMPTIBLE_NVIDIA_H100_GPUS = 1`, plus `PREEMPTIBLE_NVIDIA_L4_GPUS = 1`). Suggested justification: `"single-GPU research fine-tuning and inference benchmarking for a personal project"`.
  5. **Vertex AI credit test:** Enable the Vertex AI API and execute one tiny Gemini call via Vertex AI; check the Cloud Billing report the next day to confirm the charge drew from credit rather than cash. (Reminder: AI Studio API keys are NOT covered by the `$300` credit, and Gemini outputs must NEVER be used as training data under `AGENTS.md §8 L1`.)
  6. **Quota refusal fallback & Neon DB note:** If GPU quota is refused, Vast.ai/RunPod (~`$215–325` cash for 80–120 H100-h) is evaluated at the post-Phase-Z Decision Gate (`ADR-010`). Separately, note for Phase Z4/Z5 that the Neon Free tier limit is `1 GB` per project (raised `2 Oct 2026`), so the live demo DB will keep a rolling `14`-day window per `§1.5.1` while local Postgres holds the full `30`-day `snap_v2`.
- **Command / tool:** Manual actions in Google Cloud Console (`https://console.cloud.google.com/billing`, `https://console.cloud.google.com/iam-admin/quotas`, Vertex AI API) plus one tiny test call.
- **Inputs (exports):** `docs/PROJECT_SPEC_V2.md §0.5`, `.env.example` (`VERTEX_PROJECT`, `VERTEX_LOCATION=us-central1`)
- **Outputs expected:**
  - Updated `docs/human_gates/Z0-cloud.md` `Status` line (`done (YYYY-MM-DD, owner)`)
  - Reported `$300` credit expiry date recorded in `docs/progress.md`
  - Confirmed Vertex AI `$1` billing test result and GPU quota approval/refusal status
- **Estimated time:** ~1 hour (plus quota/billing report confirmation)
- **Definition of done:** Owner completes steps 1–5, confirms the credit expiry date and Vertex AI credit billing check, and replies `"HUMAN gate Z0-cloud done"` with the credit expiry date (and GPU quota status if already known).
- **Status:** done (2026-12-24, owner)
- **Verification note (2026-12-24):** Project `gen-lang-client-0524487169` (`gdelt-free`, billing account `0121C3-51A27E-CB8C16`, paid enabled). Credits confirmed: `$300.00` Welcome credit (`100%` available, `2026-12-09` to `2027-03-10`) + `$4.87` Google Developer Program monthly benefit (`2026-12-09` to `2027-12-09`). Required APIs enabled (`aiplatform`, `compute`, `run`, `artifactregistry`, `secretmanager`, `cloudscheduler`, `iam`, `iamcredentials`, `monitoring`, `logging`). Approved quotas verified: `GPUS_ALL_REGIONS = 1.0`, `PREEMPTIBLE_NVIDIA_L4_GPUS = 1.0`, `NVIDIA_L4_GPUS = 1.0` (`us-central1`; Case `4970e052-4b04-4cfa-aa26-437ba8a48455`). Live Vertex AI ADC smoke check passed on `global` for both `gemini-3.5-flash-lite` (`reports/deploy/vertex_smoke_20261224T052517Z.json`, `1476.06 ms`, `$0.00000325`) and `gemini-3.1-flash-lite` (`1321.1 ms`, `$0.00000325`).
- **Verified Billing Report receipt (2026-12-25, owner Console check — Billing -> Reports, Group by Service):** Confirmed `$0.00` net cash billed to card across all services (credits covered 100% of usage):
  - `Vertex AI`: `$0.56` usage, `-$0.56` credits, `$0.00` subtotal
  - `Cloud Run`: `$2.21` usage, `-$2.21` credits, `$0.00` subtotal
  - `Compute Engine`: `$1.96` usage, `-$1.96` credits, `$0.00` subtotal
  - `Cloud Memorystore for Redis`: `$0.03` usage, `-$0.03` credits, `$0.00` subtotal
  - `Cloud SQL`: `$0.01` usage, `-$0.01` credits, `$0.00` subtotal
  - `Gemini API` (prior dev runs): `$5.13` usage, `-$5.13` credits, `$0.00` subtotal
  - `Artifact Registry` / `Cloud Logging` / `Cloud Storage` / `Networking`: `$0.00`
  - **Total card charge:** `$0.00` (`$4.77` Priority 3 cloud/GPU/Vertex usage total; Welcome credit remaining `$297.16`). Note: re-check Billing -> Credits if the `$10` monthly Developer Program credit reaches `$0` to confirm Vertex AI continues drawing from the `$300` Welcome credit.
