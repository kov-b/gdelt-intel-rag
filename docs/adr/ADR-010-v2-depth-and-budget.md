# ADR-010: v2 Depth Levels and Compute Budget (`Accepted — $0 Path`)

- **Status:** Accepted (2026-12-21, kov)
- **Date:** `2026-12-21`
- **Credit / Quota Status:** `$0` free-plan path. GCP welcome credit was not activated (`docs/human_gates/Z0-cloud.md` remains deferred). GPU quotas were not requested.
- **Credit Expiry Date:** `N/A — $0 tier`
- **v2.0-base Headline Numbers (`src`-tagged):** Golden `v2.0.0` is promoted after [`Z5-review`](../human_gates/Z5-review.md). Fresh `v2` DEV/TEST headline evals remain blocked until a restored `snap_v2` dump and an LLM credential are available for [`Z6-eval`](../human_gates/Z6-eval.md).

## Chosen Path

**`$0` Path.** Skip billable `C-gpu` and `D-gpu` workloads. README / tech-report language for those GPU tracks: `Not run — hardware/budget gated`.

## Recommended Levels (Per `docs/PROJECT_SPEC_V2.md §4.1–§4.2`)

- **Shared (`Phase B`):** `L1` (code complete at `$0`; [`B-review`](../human_gates/B-review.md) inspected)
- **Research Engineer (`Phase C`):** `C = L2` stack remains implemented; `C-gpu` **Not run — hardware/budget gated**
- **Inference / AI Systems (`Phase D`):** `D = L2` stack remains implemented; `D-gpu` **Not run — hardware/budget gated**
- **Applied AI / FDE (`Phase E`):** `E = L2` (E2 timing + E3 review done at `$0`; E1 video still needs a local LLM + recording)

## Budget & Hard-Stop Rules (`§10`)

- **GCP Credit Allocation:** `$0`. No Vertex eval spend, no Spot A100/H100/L4 jobs, no Cloud Run GPU.
- **Cash Buffer:** `$0`
- **Mandatory Safety Guards:** Unchanged for any later paid activation. This acceptance does not authorize `terraform apply`, GPU jobs, or paid API calls.

## Execution Order on the `$0` Path
1. Keep `Z0-cloud` and `Z4-deploy` deferred.
2. `Z5-review` complete -> `Z6-eval` waiting on snapshot restore + LLM credentials -> `Z7` honest `v2.0-base` TEST baseline still pending.
3. `B-review` inspected. `C0-pilot` / `C2-main` / `C3` / `D1-l4` / `D2-h100` / `D3` Cloud Run L4: **Not run — hardware/budget gated**.
4. `E-review` E2/E3 complete; E1 video remains a local recording step.

## Explicitly Not Doing (and Why)
- No Gemini-generated outputs in training or SFT splits (`L1` terms compliance).
- No autonomous agent labels treated as human evidence (`H1` provenance rule).
- No always-on (`min_instances >= 1`) GPU endpoints (`C1` cost rule).
- No paid cloud or paid LLM calls on this acceptance.

## Revisit Trigger
- Revisit this ADR if the owner later activates GCP credit, GPU quota, or a local/open-weight LLM for Z6/Z7 evals.

## Owner Sign-Off
- **Chosen levels:** `B=L1`, `C=L2` (`C-gpu` not run), `D=L2` (`D-gpu` not run), `E=L2`
- **Budget path:** `$0` Path
- **Signed:** `human:kov` (2026-12-21)
