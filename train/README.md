# Single-GPU LoRA GRPO Training & Evaluation (`train/`)

Code and GPU job scripts for Phase C (`docs/PROJECT_SPEC_V2.md §C`, `ADR-015`): strict `L1` training data verification, multi-component GRPO rewards, `C1` SFT rejection sampling, `C3` ablations, `C4` human rollout audit, and `C5` post-cutoff paired comparison.

## Modules
- `train/config.py`: `GRPOExperimentConfig`, presets (`pilot_config`, `main_grpo_config`, `ablation_config`), and `forecast_pilot_cost` (`$230` hard stop).
- `train/reward_bridge.py`: `assert_l1_clean_train_split`, `compute_ablation_reward` (`full`, `correctness_only`, `no_abstention`, `no_citation_gating`), `build_trl_reward_funcs`, and `should_early_abort`.
- `train/sft_rejection.py`: `filter_rejection_samples` (blocks Gemini provenance per `L1`) and `export_sft_jsonl`.
- `train/curves.py`: Pure-Python SVG renderers for `C3` ablation margins and decomposed GRPO curves (`total_reward`, `answer_exact`, `citation_valid`, `abstention_correct`).
- `train/grpo_runner.py`: Prompt-parity GRPO dataset builder, `$0` `--dry-run-sim` offline precheck, and lazy-imported TRL/PEFT trainer with `--resume-from-checkpoint`.
- `train/hacking_audit.py`: `50` high-reward + `20` random rollout exporter (`label_source=""`) and `human:<id>` summarizer.
- `train/eval_compare.py`: Post-cutoff paired comparator (`selected_on_split != "test"` guard, identical context parity, bootstrap `CI95`).
- `train/gpu_jobs/`: Spot A100-80GB scripts (`c0_pilot_grpo.sh`, `c2_main_grpo.sh`, `c3_ablations.sh`) with `--max-run-duration` caps and `EXIT` delete traps.

## Zero-Cost Precheck (`$0`)

```bash
PYTHONPATH=.:src:env:serve:train .venv/bin/python -m train.grpo_runner --dry-run-sim
```

Generates `reports/rl/c_l1_train_audit.json`, `reports/rl/c_ablation_precheck_offline.json`, and `reports/rl/c_ablation_precheck.svg`. See [`docs/human_gates/C-gpu.md`](../docs/human_gates/C-gpu.md) before launching Spot A100 jobs.
