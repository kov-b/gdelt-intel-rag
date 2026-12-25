# ADR-010: v2 Depth Levels and Compute Budget (`Accepted — Priority 3 <= $25 Credit Cap`)

- **Status:** Accepted (2026-12-24, kov — Priority 3 <= `$25` Credit Cap; amended from 2026-12-21 `$0` path)
- **Date:** `2026-12-24`
- **Credit / Quota Status:** Project `gen-lang-client-0524487169` (`gdelt-free`) holds `$300.00` Welcome credit (`2026-12-09` to `2027-03-10`, `100%` available) + `$4.87` Google Developer Program benefit (`2026-12-09` to `2027-12-09`). `GPUS_ALL_REGIONS = 1.0`, `PREEMPTIBLE_NVIDIA_L4_GPUS = 1.0`, and `NVIDIA_L4_GPUS = 1.0` approved in `us-central1` (`docs/human_gates/Z0-cloud.md`).
- **Credit Expiry Date:** `2027-03-10` (Welcome credit `$300.00`) / `2027-12-09` (Developer Program benefit `$4.87`)
- **v2.0-base Headline Numbers (`src`-tagged):** Golden `v2.0.0` is promoted (`150 dev / 292 test`). Paired `v0.2c -> v2.5_agent_mcp` DEV run completed (`evals/results/v2.5_agent_mcp_dev__2026-12-24T03-15-01Z.json`); sealed `golden_v2.0.0` `TEST` runs via Vertex AI `global` (`~$0.45` from GCP credit). `Z6-eval` human labels remain `waiting`.

## Chosen Path

**Priority 3 Credit-Backed Cap (`<= $25`, `$0` cash out-of-pocket).** Authorize credit-covered `Z4-deploy`, sealed `golden_v2.0.0` `TEST` via Vertex AI `global`, `D1-l4` Spot L4 benchmark (`<= $0.64`), and `D3` scale-to-zero Cloud Run L4 smoke/teardown (`~$1–$2`). `D2-h100` remains optional/quota-gated (Spot H100 quota not currently listed in `us-central1`). `C-gpu` stays **`Not run — hardware/budget gated`**.

## Recommended Levels (Per `docs/PROJECT_SPEC_V2.md §4.1–§4.2`)

- **Shared (`Phase B`):** `L1` (code complete at `$0`; [`B-review`](../human_gates/B-review.md) done)
- **Research Engineer (`Phase C`):** `C = L2` stack remains implemented; `C-gpu` **Not run — hardware/budget gated**
- **Inference / AI Systems (`Phase D`):** `D = L2` stack implemented; `D1-l4` and `D3` authorized under `<= $25` credit cap (`D2-h100` quota-gated)
- **Applied AI / FDE (`Phase E`):** `E = L2` (`E2` timing + `E3` review done at `$0`; `E1` video still pending)

## Budget & Hard-Stop Rules (`§10`)

- **GCP Credit Allocation:** Hard cap **`$25.00`** total across Priority 3 (drawn from `$300.00` Welcome credit + `$4.87` Developer benefit; target `$20.00` or less).
- **Cash Buffer:** `$0` (stop immediately if credit billing stops applying or spend reaches `$20–$25`).
- **Mandatory Safety Guards:** Spot VMs enforce `--max-run-duration` + `EXIT` deletion traps; Cloud Run enforces `min_instance_count = 0` and `enable_cloud_nat = false`; `Z4-deploy` uses Neon `1 GB` + Upstash free tiers; Vertex AI uses `LLM_PROVIDER=vertex` (`VERTEX_LOCATION=global`), never AI Studio for credit-backed runs.

## Execution Order on the Priority 3 Credit Cap
1. `Z0-cloud` — **done** (`2026-12-24`).
2. Sealed `golden_v2.0.0` `TEST` (`n = 292`) via Vertex AI `global` — **done** (`$0.5021` credit).
3. `D1-l4` live `2×2` L4 vLLM vs SGLang × BF16 vs FP8 benchmark — **done** (`asia-southeast1-b`, `0` VMs / `0` disks remaining).
4. `D3` scale-to-zero Cloud Run L4 GPU smoke + live `D4` `VerifierCascadeLLMClient` verification & immediate teardown — **done** (`us-central1`, `Qwen/Qwen3-8B-FP8`, `0` services / `0` repos remaining).
5. `Z4-deploy` full managed GCP Terraform smoke (`Cloud SQL PG16 + Memorystore Redis + Cloud Run api/mcp/migrate/seed`) + live `/parity-check`, `cloud_smoke.py`, `10×` genuine `0→1` cold starts & immediate `terraform destroy` — **done** (`2026-12-25`, `us-central1`, `0` billable GCP resources remaining, `$0.00/mo` recurring; cumulative Priority 3 spend `~$2.50 / $25.00` credit, `$0` cash). Optional permanent `$0/mo` live URL remains ready whenever owner adds Neon + Upstash.
6. `C-gpu` remains **Not run — hardware/budget gated**. `D2-h100` remains **quota-gated** (`NVIDIA_A100_80GB_GPUS = 0` / no H100 quota in `us-central1`).

## Explicitly Not Doing (and Why)
- No Gemini-generated outputs in training or SFT splits (`L1` terms compliance).
- No autonomous agent labels treated as human evidence (`H1` provenance rule).
- No always-on (`min_instances >= 1`) GPU endpoints (`C1` cost rule).
- No Cloud NAT (`~$32/mo`) or `C-gpu` A100 training (`<= $230` exceeds `$25` Priority 3 cap).

## Revisit Trigger
- Revisit this ADR only if the owner expands the budget cap, approves `C-gpu`, or receives Spot H100 quota.

## Owner Sign-Off
- **Chosen levels:** `B=L1`, `C=L2` (`C-gpu` not run), `D=L2` (`D1-l4` + `D3` authorized <= `$25`), `E=L2`
- **Budget path:** Priority 3 Credit-Backed Cap (`<= $25` from GCP credits)
- **Signed:** `human:kov` (2026-12-24)
