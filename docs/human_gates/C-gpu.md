# HUMAN gate C-gpu — Single-GPU GRPO Pilot, Main Training, Ablations & Hacking Audit

- **Phase / step:** `C0`–`C6` / `C-gpu` (`docs/PROJECT_SPEC_V2.md §C`, `AGENTS.md §8 C1`, `H1`, `L1`)
- **Why a human must do this:** Only the repository owner may authorize billable Spot A100/H100 training jobs (`<= $230` hard cap per `ADR-010`), approve the `C0` pilot GO/NO-GO cost forecast, complete the `50 + 20` rollout reward-hacking audit (`C4-hacking`), and authorize Hugging Face adapter release (`C6`).
- **Staged `$0` Deliverables Ready:**
  - `L1`-verified `5,000`-task `train` audit (`gemini_hits: 0`, `canary_context_hits: 0`): [`reports/rl/c_l1_train_audit.json`](../../reports/rl/c_l1_train_audit.json)
  - Offline `4`-mode reward-hacking ablation precheck & SVG: [`reports/rl/c_ablation_precheck_offline.json`](../../reports/rl/c_ablation_precheck_offline.json), [`reports/rl/c_ablation_precheck.svg`](../../reports/rl/c_ablation_precheck.svg)
  - Training stack, prompt-parity GRPO runner, `C4` audit CLI, `C5` paired evaluator & Spot job cards: [`train/README.md`](../../train/README.md), [`train/gpu_jobs/c0_pilot_grpo.sh`](../../train/gpu_jobs/c0_pilot_grpo.sh), [`train/gpu_jobs/c2_main_grpo.sh`](../../train/gpu_jobs/c2_main_grpo.sh), [`train/gpu_jobs/c3_ablations.sh`](../../train/gpu_jobs/c3_ablations.sh)
  - Model card & audit documentation: [`docs/model_card.md`](../model_card.md), [`docs/rl/hacking_audit.md`](../rl/hacking_audit.md)
- **Deferred Workloads & Cost Guardrails (`Z0-cloud` + `B-review` Prerequisites):**
  1. Complete [`docs/human_gates/Z0-cloud.md`](Z0-cloud.md) (paid billing, `$300`+`$20` budget alerts, Spot GPU quotas) and [`docs/human_gates/B-review.md`](B-review.md).
  2. **`C0-pilot` Timing Pilot (`<= 2h`, `<= $5`):**
     ```bash
     export GCP_PROJECT_ID=<your-project>
     bash train/gpu_jobs/c0_pilot_grpo.sh
     ```
     Evaluate `forecast_pilot_cost` from measured `s/step` against the `$230.00` hard cap (`GO`/`NO_GO`).
  3. **`C2-main` & `C3-ablations` (`<= $230` cumulative hard stop):** Run `c2_main_grpo.sh` (checkpoints synced to GCS every `50` steps + Spot auto-resume) and `c3_ablations.sh` (`patience = 2` early abort on DEV drop).
  4. **`C4-hacking` Owner Rollout Audit:** Export `50` top-reward + `20` random rollouts via `train.hacking_audit export`, classify `"truly_correct" | "hack" | "ambiguous"` with `"label_source": "human:<your-id>"`, summarize into `docs/rl/hacking_audit.md`, and run `C5` (`train/eval_compare.py`) + `C6` HF upload.
  5. Update `Status:` below to `done (<YYYY-MM-DD>, <your-id>)` once completed.
- **Status:** waiting
