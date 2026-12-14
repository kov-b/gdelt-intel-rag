"""Post-cutoff TEST & live-split paired comparator with bootstrap CIs (`§C5`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from gdelt_env.harness import SingleTurnHarness, _bootstrap_ci
from gdelt_env.rewards import compute_reward
from gdelt_env.schemas import ANSWERABLE_FAMILIES, EnvTask


def evaluate_model_predictions(
    tasks: Sequence[EnvTask],
    predictions_by_model: dict[str, dict[str, str]],
    *,
    split_name: str,
    selected_on_split: str = "dev",
    baseline_model: str = "base",
    cost_per_query_usd: dict[str, float] | None = None,
    bootstrap_samples: int = 400,
) -> dict[str, Any]:
    """Compare models at identical context parity with paired bootstrap CI95 over baselines."""
    if selected_on_split == "test":
        raise ValueError(
            "Model checkpoint selection must use `dev`, never `test` (§C review guard)"
        )

    task_list = list(tasks)
    cost_map = cost_per_query_usd or {}
    harness = SingleTurnHarness()
    per_model_exact_vectors: dict[str, list[float]] = {}
    results: dict[str, Any] = {}

    for model_name, preds in predictions_by_model.items():

        def _policy(task: EnvTask, _preds: dict[str, str] = preds) -> str:
            return _preds.get(task.task_id, "")

        summary = harness.evaluate(
            task_list,
            _policy,
            bootstrap_samples=bootstrap_samples,
        )
        exact_vec: list[float] = []
        for task in tasks:
            if task.family in ANSWERABLE_FAMILIES:
                rep = compute_reward(task, _policy(task)).verification
                exact_vec.append(1.0 if rep.exact_correct else 0.0)
        per_model_exact_vectors[model_name] = exact_vec

        exact_mean = float(summary["answerable_exact"]["mean"])
        q_cost = float(cost_map.get(model_name, 0.0))
        cost_per_1k_correct = round((q_cost * 1000.0) / exact_mean, 4) if exact_mean > 0 else 0.0
        summary["cost_usd_per_1k_correct"] = cost_per_1k_correct
        results[model_name] = summary

    paired_deltas: dict[str, Any] = {}
    if baseline_model in per_model_exact_vectors:
        base_vec = per_model_exact_vectors[baseline_model]
        for model_name, vec in per_model_exact_vectors.items():
            if model_name == baseline_model or len(vec) != len(base_vec):
                continue
            diffs = [a - b for a, b in zip(vec, base_vec, strict=True)]
            paired_deltas[f"{model_name}_minus_{baseline_model}_exact"] = _bootstrap_ci(
                diffs, samples=bootstrap_samples, seed=42
            )

    return {
        "schema_version": "1.0",
        "benchmark_name": "gdelt-intel-rag-v2",
        "split": split_name,
        "selected_on_split": selected_on_split,
        "context_parity": True,
        "n_tasks": len(tasks),
        "models": results,
        "paired_deltas": paired_deltas,
    }
