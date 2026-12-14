"""Research Engineer GRPO post-training, ablation, hacking-audit & paired eval suite (§C)."""

from train.config import (
    GRPOExperimentConfig,
    RewardAblationMode,
    ablation_config,
    forecast_pilot_cost,
    main_grpo_config,
    pilot_config,
)
from train.eval_compare import evaluate_model_predictions
from train.hacking_audit import export_hacking_audit_sample, summarize_completed_audit
from train.reward_bridge import (
    assert_l1_clean_train_split,
    build_trl_reward_funcs,
    compute_ablation_reward,
    should_early_abort,
)
from train.sft_rejection import export_sft_jsonl, filter_rejection_samples

__all__ = [
    "GRPOExperimentConfig",
    "RewardAblationMode",
    "ablation_config",
    "assert_l1_clean_train_split",
    "build_trl_reward_funcs",
    "compute_ablation_reward",
    "evaluate_model_predictions",
    "export_hacking_audit_sample",
    "export_sft_jsonl",
    "filter_rejection_samples",
    "forecast_pilot_cost",
    "main_grpo_config",
    "pilot_config",
    "should_early_abort",
    "summarize_completed_audit",
]
