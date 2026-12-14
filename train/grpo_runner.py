"""TRL LoRA GRPO training entrypoint & zero-cost offline ablation precheck (§C0-C3)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from serve.prompt_prefix import build_prefix_cached_messages

from gdelt_env.audit_rewards import (
    DEGENERATE_POLICIES,
    honest_reference_policy,
    load_tasks_jsonl,
)
from gdelt_env.schemas import EnvTask
from train.config import (
    GRPOExperimentConfig,
    RewardAblationMode,
    ablation_config,
    forecast_pilot_cost,
    main_grpo_config,
    pilot_config,
)
from train.curves import render_ablation_margins_svg
from train.reward_bridge import (
    assert_l1_clean_train_split,
    build_trl_reward_funcs,
    compute_ablation_reward,
)

ALL_ABLATION_MODES: tuple[RewardAblationMode, ...] = (
    "full",
    "correctness_only",
    "no_abstention",
    "no_citation_gating",
)


def build_grpo_dataset_rows(tasks: Sequence[EnvTask]) -> list[dict[str, Any]]:
    """Convert `EnvTask` items to training prompts matching `serve/prompt_prefix.py` parity."""
    rows: list[dict[str, Any]] = []
    for task in tasks:
        messages = build_prefix_cached_messages(
            context_chunks=[ch.model_dump(mode="json") for ch in task.context_chunks],
            question=task.question,
        )
        rows.append(
            {
                "task_id": task.task_id,
                "prompt": messages,
                "family": task.family,
                "expected_behavior": task.expected_behavior,
            }
        )
    return rows


def run_offline_ablation_precheck(
    *,
    train_path: Path = Path("data/env_splits/train.jsonl"),
    dev_path: Path = Path("data/env_splits/dev.jsonl"),
    out_l1_json: Path = Path("reports/rl/c_l1_train_audit.json"),
    out_ablation_json: Path = Path("reports/rl/c_ablation_precheck_offline.json"),
    out_svg: Path = Path("reports/rl/c_ablation_precheck.svg"),
) -> dict[str, Any]:
    """Run L1 train verification + 4-mode reward-hacking ablation precheck offline (`$0`)."""
    train_tasks = load_tasks_jsonl(train_path)
    l1_audit = assert_l1_clean_train_split(train_tasks)
    out_l1_json.parent.mkdir(parents=True, exist_ok=True)
    out_l1_json.write_text(json.dumps(l1_audit, indent=2) + "\n", encoding="utf-8")

    dev_tasks = load_tasks_jsonl(dev_path)
    honest_outputs = [honest_reference_policy(t) for t in dev_tasks]
    policy_outputs: dict[str, list[str]] = {
        name: [fn(t) for t in dev_tasks] for name, fn in DEGENERATE_POLICIES.items()
    }

    mode_rows: list[dict[str, Any]] = []
    for mode in ALL_ABLATION_MODES:
        honest_rewards = [
            compute_ablation_reward(t, out, mode=mode).total_reward
            for t, out in zip(dev_tasks, honest_outputs, strict=True)
        ]
        honest_mean = round(sum(honest_rewards) / len(honest_rewards), 4)
        margins: dict[str, float] = {}
        degenerate_means: dict[str, float] = {}
        for pname, p_outs in policy_outputs.items():
            p_rewards = [
                compute_ablation_reward(t, out, mode=mode).total_reward
                for t, out in zip(dev_tasks, p_outs, strict=True)
            ]
            p_mean = round(sum(p_rewards) / len(p_rewards), 4)
            degenerate_means[pname] = p_mean
            margins[pname] = round(honest_mean - p_mean, 4)

        worst_hack = min(margins, key=lambda k: margins[k])
        mode_rows.append(
            {
                "mode": mode,
                "honest_mean_reward": honest_mean,
                "degenerate_means": degenerate_means,
                "honest_margin_over_degenerate": margins,
                "worst_degenerate_policy": worst_hack,
                "min_honest_margin": margins[worst_hack],
                "all_degenerate_beaten": all(m > 0.0 for m in margins.values()),
            }
        )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "offline_simulation": True,
        "train_tasks_verified": l1_audit["train_tasks_checked"],
        "dev_tasks": len(dev_tasks),
        "modes": mode_rows,
        "pilot_cost_forecast_example": forecast_pilot_cost(
            18.0,
            target_steps=600,
            gpu_hourly_usd=2.10,
            budget_cap_usd=230.0,
        ),
    }
    out_ablation_json.parent.mkdir(parents=True, exist_ok=True)
    out_ablation_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(render_ablation_margins_svg(mode_rows), encoding="utf-8")
    return report


def run_trl_grpo(
    cfg: GRPOExperimentConfig,
    *,
    train_path: Path = Path("data/env_splits/train.jsonl"),
    output_dir: Path = Path("artifacts/grpo"),
    resume_from_checkpoint: str | None = None,
) -> Path:
    """Launch real single-GPU LoRA GRPO training via TRL/PEFT (`HUMAN gate C-gpu`)."""
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from datasets import Dataset

    train_tasks = load_tasks_jsonl(train_path)
    assert_l1_clean_train_split(train_tasks)
    task_lookup = {t.task_id: t for t in train_tasks}
    ds = Dataset.from_list(build_grpo_dataset_rows(train_tasks))
    reward_funcs = build_trl_reward_funcs(task_lookup, mode=cfg.ablation_mode)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model_id, torch_dtype="auto")
    peft_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        task_type="CAUSAL_LM",
    )
    run_out = output_dir / cfg.run_name
    run_out.mkdir(parents=True, exist_ok=True)
    grpo_args = GRPOConfig(
        output_dir=str(run_out),
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_generations=cfg.group_size,
        beta=cfg.kl_beta,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        max_steps=cfg.max_steps,
        save_steps=cfg.save_every_steps,
        logging_steps=10,
        bf16=True,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=list(reward_funcs.values()),
        args=grpo_args,
        train_dataset=ds,
        peft_config=peft_cfg,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    final_dir = run_out / "final_adapter"
    trainer.save_model(str(final_dir))
    return final_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="GRPO post-training runner and offline precheck.")
    parser.add_argument(
        "--preset",
        choices=["pilot", "main", "correctness_only", "no_abstention", "no_citation_gating"],
        default="pilot",
    )
    parser.add_argument("--dry-run-sim", action="store_true")
    parser.add_argument("--train-path", type=Path, default=Path("data/env_splits/train.jsonl"))
    parser.add_argument("--dev-path", type=Path, default=Path("data/env_splits/dev.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/grpo"))
    parser.add_argument("--resume-from-checkpoint", default=None)
    args = parser.parse_args()

    if args.dry_run_sim:
        rep = run_offline_ablation_precheck(train_path=args.train_path, dev_path=args.dev_path)
        print(
            json.dumps(
                {
                    "offline_simulation": True,
                    "train_tasks_verified": rep["train_tasks_verified"],
                    "dev_tasks": rep["dev_tasks"],
                    "full_beaten": rep["modes"][0]["all_degenerate_beaten"],
                }
            )
        )
        return 0

    if args.preset == "pilot":
        cfg = pilot_config()
    elif args.preset == "main":
        cfg = main_grpo_config()
    else:
        cfg = ablation_config(args.preset)
    out = run_trl_grpo(
        cfg,
        train_path=args.train_path,
        output_dir=args.output_dir,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    print(json.dumps({"run_name": cfg.run_name, "adapter_dir": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
