"""GRPO LoRA training configurations and Spot GPU cost forecaster (§C0-C3)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RewardAblationMode = Literal[
    "full",
    "correctness_only",
    "no_abstention",
    "no_citation_gating",
]


class GRPOExperimentConfig(BaseModel):
    """Configuration for single-GPU LoRA GRPO training and reward ablations (§C0-C3)."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = Field(min_length=1, max_length=64)
    base_model_id: str = "Qwen/Qwen3-8B"
    base_model_licence: str = "Apache-2.0"
    base_model_cutoff: str = "2026-03"
    ablation_mode: RewardAblationMode = "full"

    lora_r: int = Field(default=32, ge=4, le=128)
    lora_alpha: int = Field(default=64, ge=8, le=256)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.3)
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    group_size: int = Field(default=8, ge=2, le=16)
    kl_beta: float = Field(default=0.04, ge=0.0, le=0.5)
    learning_rate: float = Field(default=5e-6, gt=0.0, le=1e-3)
    max_prompt_length: int = Field(default=3072, ge=512, le=8192)
    max_completion_length: int = Field(default=512, ge=64, le=2048)
    per_device_train_batch_size: int = Field(default=1, ge=1, le=8)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=64)
    max_steps: int = Field(default=600, ge=1, le=10_000)
    eval_every_steps: int = Field(default=50, ge=5, le=1000)
    save_every_steps: int = Field(default=50, ge=5, le=1000)

    max_gpu_hours: float = Field(default=24.0, gt=0.0, le=100.0)
    gpu_hourly_usd: float = Field(default=2.40, gt=0.0, le=20.0)
    hard_budget_cap_usd: float = Field(default=230.0, gt=0.0, le=230.0)
    early_abort_patience: int = Field(default=2, ge=1, le=10)
    gcs_checkpoint_uri: str = ""


def pilot_config() -> GRPOExperimentConfig:
    """Return bounded C0 30-step timing pilot configuration (<= 2 GPU-hours)."""
    return GRPOExperimentConfig(
        run_name="c0-pilot-grpo",
        max_steps=30,
        eval_every_steps=15,
        save_every_steps=15,
        max_gpu_hours=2.0,
    )


def main_grpo_config() -> GRPOExperimentConfig:
    """Return C2 main LoRA GRPO experiment configuration."""
    return GRPOExperimentConfig(
        run_name="c2-main-grpo",
        ablation_mode="full",
        max_steps=600,
        eval_every_steps=50,
        save_every_steps=50,
    )


def ablation_config(mode: RewardAblationMode) -> GRPOExperimentConfig:
    """Return C3 shorter matched-init ablation configuration."""
    return GRPOExperimentConfig(
        run_name=f"c3-ablation-{mode}",
        ablation_mode=mode,
        max_steps=300,
        eval_every_steps=50,
        save_every_steps=50,
        max_gpu_hours=10.0,
    )


def forecast_pilot_cost(
    measured_sec_per_step: float,
    *,
    target_steps: int,
    gpu_hourly_usd: float,
    budget_cap_usd: float = 230.0,
) -> dict[str, Any]:
    """Project GPU-hours and dollar cost from pilot `s/step` against hard `$230` cap."""
    sec = max(0.01, float(measured_sec_per_step))
    steps = max(1, int(target_steps))
    rate = max(0.01, float(gpu_hourly_usd))
    projected_hours = (sec * steps) / 3600.0
    projected_usd = projected_hours * rate
    within_budget = projected_usd <= float(budget_cap_usd)
    return {
        "measured_sec_per_step": round(sec, 3),
        "target_steps": steps,
        "gpu_hourly_usd": round(rate, 3),
        "budget_cap_usd": round(float(budget_cap_usd), 2),
        "projected_gpu_hours": round(projected_hours, 2),
        "projected_usd": round(projected_usd, 2),
        "within_budget": within_budget,
        "decision": "GO" if within_budget else "NO_GO",
    }
