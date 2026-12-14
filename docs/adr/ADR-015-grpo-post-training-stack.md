# ADR-015: Single-GPU LoRA GRPO Post-Training Stack, Ablations & Audit Controls

- **Status:** Accepted (`Phase C`, `2026-12-14`)
- **Context:** Phase C (`docs/PROJECT_SPEC_V2.md §C`) tests whether LoRA GRPO post-training in `gdelt_env` (`B1`–`B6`) improves `Qwen/Qwen3-8B` on post-cutoff grounded RAG tasks under strict `L1` training data hygiene, `$230` Spot compute budget enforcement, reward-hacking audits (`C4-hacking`), and identical-context paired evaluation (`C5`).

## Decisions

1. **Base Model & Prompt Parity (`train/config.py`, `train/grpo_runner.py`):**
   - Base model fixed at `Qwen/Qwen3-8B` (`Apache-2.0`, knowledge cutoff `2026-03`, `max_prompt_length = 3072`, `max_completion_length = 512`), guaranteeing `test` (`2026-12-04..2026-12-13`) and weekly `live-YYYYWW` (`>= 2026-12-14`) splits sit strictly post-cutoff (`docs/model_card.md`).
   - GRPO prompts call `serve.prompt_prefix.build_prefix_cached_messages` directly so training prompts match serving prompts byte-for-byte.

2. **Trainer Stack (`TRL` + `PEFT` + `Transformers`, Lazy GPU Imports):**
   - `run_trl_grpo` lazy-imports `torch`, `transformers`, `peft` (`LoraConfig`, `r=32`, `alpha=64`), and `trl` (`GRPOConfig`, `GRPOTrainer`, `group_size=8`, `kl_beta=0.04`, `lr=5e-6`, `bf16=True`) with checkpointing every `50` steps and Spot pre-emption `--resume-from-checkpoint`.
   - Keeping GPU frameworks lazy-imported preserves fast CPU CI (`mypy --strict`, `pytest`) without installing CUDA wheels locally.

3. **Strict `L1` Provenance Guard & Decomposed Reward Ablations (`train/reward_bridge.py`, `train/sft_rejection.py`):**
   - `assert_l1_clean_train_split` rejects any training batch containing non-`train` tasks, non-`snap_train_v2` rows, `"gemini"` provenance, or `CNRY-*` tokens before training starts.
   - `filter_rejection_samples` enforces `L1` on optional `C1` SFT warm starts (`"gemini" in source_model.lower()` raises `ValueError`).
   - `build_trl_reward_funcs` exposes `total`, `answer_correct`, `citation_valid`, `abstention_correct`, and `acl_compliant` component signals so training curves never collapse to total-reward-only plots (`train/curves.py`).

4. **Spot Cost Guard, Hacking Audit & `TEST` Selection Barrier (`train/hacking_audit.py`, `train/eval_compare.py`):**
   - `forecast_pilot_cost` projects full-run hours and USD from `C0-pilot` `30`-step timing against the `$230.00` hard cap (`GO`/`NO_GO`).
   - `export_hacking_audit_sample` writes `50` top-reward + `20` random rollouts (`label_source=""`) for owner inspection (`HUMAN gate C-gpu` / `C4-hacking`), and `summarize_completed_audit` requires valid `human:<id>` provenance.
   - `evaluate_model_predictions` raises `ValueError` if `selected_on_split == "test"`, forcing checkpoint selection strictly on `dev`.

## Consequences
- All `5,000` `train` tasks pass `L1` verification (`reports/rl/c_l1_train_audit.json`) and `4`-mode reward-hacking ablation behavior is pre-verified offline (`reports/rl/c_ablation_precheck_offline.json`, `offline_simulation: true`) at `$0` cost; Spot GPU runs (`C0`, `C2`, `C3`), human rollout audit (`C4`), and Hugging Face adapter release (`C6`) await `HUMAN gate C-gpu`.
