# ADR-010: v2 Depth Levels and Compute Budget (`Proposed — Pending Owner Sign-Off`)

- **Status:** Proposed (`pending owner sign-off after Z0-cloud & v2.0-base human gates`)
- **Date:** `2026-12-21`
- **Credit / Quota Status:** `$300` GCP welcome credit deferred under owner `$0` free-plan decision (`docs/human_gates/Z0-cloud.md`); GPU quotas pending owner request.
- **Credit Expiry Date:** `<owner fills from GCP Billing -> Credits>`
- **v2.0-base Headline Numbers (`src`-tagged):** Pending owner completion of [`Z5-review`](../human_gates/Z5-review.md) and [`Z6-eval`](../human_gates/Z6-eval.md) (`golden_v2.0.0` + `human:<id>` judge validation).

## Recommended Levels (Per `docs/PROJECT_SPEC_V2.md §4.1–§4.2`)

- **Shared (`Phase B`):** `L1` (code complete at `$0`; waiting on [`B-review`](../human_gates/B-review.md))
- **Research Engineer (`Phase C`):** `C = L2` (stack & offline precheck complete at `$0`; waiting on [`C-gpu`](../human_gates/C-gpu.md))
- **Inference / AI Systems (`Phase D`):** `D = L2` (client, cascade, harness & Terraform complete at `$0`; waiting on [`D-gpu`](../human_gates/D-gpu.md))
- **Applied AI / FDE (`Phase E`):** `E = L2` (hardening, onboarding kit, eval report & RLS feedback complete at `$0`; waiting on [`E-review`](../human_gates/E-review.md))

## Budget & Hard-Stop Rules (`§10`)

- **GCP Credit Allocation (target `$215–$300`):**
  - `Phase B` Vertex evals & live split: `$10–$30`
  - `Phase C` GRPO `C0` pilot (`<= $5`) + `C2` main + `C3` ablations: **hard stop `$230.00` cumulative**
  - `Phase D` L4/H100 Spot sweeps + Cloud Run L4 trials: `$25–$55`
  - `Phase E` free-tier Cloud Run CPU + Neon `1 GB` + Upstash Redis: `$0–$15`
- **Cash Buffer:** `$0–$100` (optional overrun safety net or marketplace GPU fallback if Spot quota is denied).
- **Mandatory Safety Guards:** Every Spot VM script uses `--provisioning-model="SPOT"`, `--instance-termination-action="DELETE"`, `--max-run-duration`, and `trap cleanup EXIT`; Cloud Run L4 defaults to `enable_self_hosted_gpu = false` and `min_instance_count = 0`.

## Execution Order (Once Owner Activates Cloud & Signs Human Gates)
1. `Z0-cloud` (paid billing, budgets, quotas, `$1` Vertex check) + `Z4-deploy` (free-tier live URL).
2. `Z5-review` -> `Z6-eval` -> `Z7` honest `v2.0-base` TEST baseline.
3. `B-review` -> `C0-pilot` (GO/NO-GO) -> `C2-main` + `C3` + `C4-hacking` -> `D1-l4` / `D2-h100` / `D3` Cloud Run L4.
4. `E-review` (`E2-timing`, `30`-item review, 2-min demo video) -> `F` final release tag `v2.5`.

## Explicitly Not Doing (and Why)
- No Gemini-generated outputs in training or SFT splits (`L1` terms compliance).
- No autonomous agent labels treated as human evidence (`H1` provenance rule).
- No always-on (`min_instances >= 1`) GPU endpoints (`C1` cost rule).

## Revisit Trigger
- Revisit track depth (`L2` -> `L1` minimum viable `$25–$80`) if Spot GPU quota is refused or `C0-pilot` projects `> $230.00` for training.

## Owner Sign-Off
- **Chosen levels:** `<pending: confirm B=L1, C=L?, D=L?, E=L?>`
- **Signed:** `<pending owner signature & date>`
