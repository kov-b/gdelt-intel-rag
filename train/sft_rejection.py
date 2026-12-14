"""Self-sampled verifier-filtered SFT warm-start dataset builder (`§C1`, strict L1)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from serve.prompt_prefix import build_prefix_cached_messages

from gdelt_env.rewards import compute_reward
from gdelt_env.schemas import EnvTask


def filter_rejection_samples(
    tasks: Sequence[EnvTask],
    candidates_by_task: dict[str, Sequence[str]],
    *,
    source_model: str,
    min_reward: float = 0.80,
) -> list[dict[str, Any]]:
    """Keep verifier-passing completions generated strictly by an open-weight base model (`L1`)."""
    if "gemini" in source_model.lower():
        raise ValueError(f"L1 violation: Gemini outputs cannot be used for SFT ({source_model!r})")

    kept: list[dict[str, Any]] = []
    for task in tasks:
        if task.split != "train":
            raise ValueError(f"SFT rejection sampling must run on train split, got {task.split!r}")
        best_score = float("-inf")
        best_completion = ""
        for raw in candidates_by_task.get(task.task_id, ()):
            rb = compute_reward(task, raw)
            rep = rb.verification
            if (
                rb.total_reward >= min_reward
                and rep.format_valid
                and rep.acl_compliant
                and not rep.canary_leaked
                and rep.citations_valid
                and rb.total_reward > best_score
            ):
                best_score = rb.total_reward
                best_completion = raw

        if best_completion:
            messages = build_prefix_cached_messages(
                context_chunks=[ch.model_dump(mode="json") for ch in task.context_chunks],
                question=task.question,
            )
            kept.append(
                {
                    "task_id": task.task_id,
                    "source_model": source_model,
                    "reward": round(best_score, 4),
                    "messages": [*messages, {"role": "assistant", "content": best_completion}],
                }
            )
    return kept


def export_sft_jsonl(samples: Sequence[dict[str, Any]], out_path: Path) -> int:
    """Write filtered SFT samples to JSONL cleanly."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(s, ensure_ascii=False) for s in samples]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)
