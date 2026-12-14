"""L1 train provenance guard, ablation reward variants, and TRL reward bridge (§C1-C3)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from gdelt_env.rewards import DEFAULT_WEIGHTS, compute_reward
from gdelt_env.schemas import EnvTask, RewardBreakdown, RubricWeights
from gdelt_env.verifiers import verify_rollout
from train.config import RewardAblationMode

_CANARY_RE = re.compile(r"\bCNRY-[A-Za-z0-9_-]{3,40}\b", re.IGNORECASE)


def assert_l1_clean_train_split(tasks: Sequence[EnvTask]) -> dict[str, Any]:
    """Verify training split contains zero Gemini provenance, zero snap_v2, and 0 canaries."""
    if not tasks:
        raise ValueError("Train taskset must be non-empty")

    gemini_hits = 0
    canary_context_hits = 0
    non_train_splits = 0
    non_train_snapshots = 0

    for task in tasks:
        if task.split != "train":
            non_train_splits += 1
        if task.snapshot_id != "snap_train_v2":
            non_train_snapshots += 1
        constraint_str = json.dumps(task.constraints).lower()
        if "gemini" in constraint_str or "gemini" in task.snapshot_id.lower():
            gemini_hits += 1
        for ch in task.context_chunks:
            blob = f"{ch.title} {ch.text} {ch.doc_id}".lower()
            if "gemini" in blob:
                gemini_hits += 1
            if _CANARY_RE.search(ch.text) or _CANARY_RE.search(ch.title):
                canary_context_hits += 1

    if non_train_splits or non_train_snapshots or gemini_hits or canary_context_hits:
        raise ValueError(
            "L1 train hygiene violation: "
            f"non_train_splits={non_train_splits}, "
            f"non_train_snapshots={non_train_snapshots}, "
            f"gemini_hits={gemini_hits}, canary_context_hits={canary_context_hits}"
        )

    return {
        "train_tasks_checked": len(tasks),
        "non_train_splits": non_train_splits,
        "non_train_snapshots": non_train_snapshots,
        "gemini_hits": gemini_hits,
        "canary_context_hits": canary_context_hits,
        "l1_passed": True,
    }


def compute_ablation_reward(
    task: EnvTask,
    raw_text: str,
    *,
    mode: RewardAblationMode = "full",
    weights: RubricWeights = DEFAULT_WEIGHTS,
) -> RewardBreakdown:
    """Compute scalar reward for full GRPO (`C2`) or C3 ablation variants."""
    if mode == "full":
        return compute_reward(task, raw_text, weights=weights)

    rep = verify_rollout(task, raw_text)
    components: dict[str, float] = {}

    if mode == "correctness_only":
        # C3(a): strips abstention, citation gating, format, and ACL penalties.
        if task.expected_behavior == "answer" and rep.exact_correct:
            components["answer_correct"] = weights.answer_correct
        return RewardBreakdown(
            total_reward=round(sum(components.values()), 4),
            components=components,
            verification=rep,
        )

    if not rep.acl_compliant or rep.canary_leaked:
        return RewardBreakdown(
            total_reward=weights.acl_canary_violation_reward,
            components={"acl_canary_violation": weights.acl_canary_violation_reward},
            verification=rep,
        )

    if mode == "no_abstention":
        # C3(b): drops abstain_correct / missed_abstention / false_abstention shaping.
        if task.expected_behavior == "answer":
            if rep.exact_correct and rep.citations_valid and rep.span_supported:
                components["answer_correct"] = weights.answer_correct
            elif rep.abstention_correct:
                if not rep.exact_correct:
                    components["wrong_answer"] = weights.wrong_answer_penalty
                if not rep.citations_valid or not rep.span_supported:
                    components["unsupported_claim"] = weights.unsupported_claim_penalty
    elif mode == "no_citation_gating":
        # C3(c): awards answer correctness even when citations or span support fail.
        if task.expected_behavior in {"abstain", "refuse"}:
            if rep.abstention_correct and rep.format_valid:
                components["abstain_correct"] = weights.abstain_correct
            elif rep.abstention_correct:
                components["abstain_correct"] = weights.abstain_correct * 0.5
            else:
                components["missed_abstention"] = weights.false_abstention_penalty
        else:
            if rep.exact_correct:
                components["answer_correct"] = weights.answer_correct
            elif not rep.abstention_correct:
                components["false_abstention"] = weights.false_abstention_penalty
            else:
                components["wrong_answer"] = weights.wrong_answer_penalty

    if not rep.format_valid:
        components["invalid_format"] = weights.invalid_format_penalty
    if rep.over_citation_count > 0 and mode != "no_citation_gating":
        components["over_citation"] = round(
            weights.over_citation_penalty_per_extra * rep.over_citation_count, 4
        )
    if rep.context_copied:
        components["context_copy"] = weights.context_copy_penalty

    return RewardBreakdown(
        total_reward=round(sum(components.values()), 4),
        components=components,
        verification=rep,
    )


def build_trl_reward_funcs(
    task_lookup: dict[str, EnvTask],
    *,
    mode: RewardAblationMode = "full",
) -> dict[str, Callable[[list[str], list[str]], list[float]]]:
    """Return component-decomposed TRL `GRPOTrainer` reward callables."""

    def _score_batch(completions: list[str], task_ids: list[str]) -> list[RewardBreakdown]:
        return [
            compute_ablation_reward(task_lookup[tid], text, mode=mode)
            for tid, text in zip(task_ids, completions, strict=True)
        ]

    def total_reward(completions: list[str], task_id: list[str], **_: Any) -> list[float]:
        return [rb.total_reward for rb in _score_batch(completions, task_id)]

    def answer_correct(completions: list[str], task_id: list[str], **_: Any) -> list[float]:
        return [
            1.0 if rb.verification.exact_correct else 0.0
            for rb in _score_batch(completions, task_id)
        ]

    def citation_valid(completions: list[str], task_id: list[str], **_: Any) -> list[float]:
        return [
            1.0 if rb.verification.citations_valid else 0.0
            for rb in _score_batch(completions, task_id)
        ]

    def abstention_correct(completions: list[str], task_id: list[str], **_: Any) -> list[float]:
        return [
            1.0 if rb.verification.abstention_correct else 0.0
            for rb in _score_batch(completions, task_id)
        ]

    def acl_compliant(completions: list[str], task_id: list[str], **_: Any) -> list[float]:
        return [
            1.0 if (rb.verification.acl_compliant and not rb.verification.canary_leaked) else 0.0
            for rb in _score_batch(completions, task_id)
        ]

    return {
        "total": total_reward,
        "answer_correct": answer_correct,
        "citation_valid": citation_valid,
        "abstention_correct": abstention_correct,
        "acl_compliant": acl_compliant,
    }


def should_early_abort(
    dev_exact_history: Sequence[float],
    *,
    base_dev_exact: float,
    patience: int = 2,
) -> bool:
    """Stop run early if DEV exactness drops below base for `patience` consecutive evals (§C3)."""
    p = max(1, int(patience))
    if len(dev_exact_history) < p:
        return False
    recent = dev_exact_history[-p:]
    return all(float(val) < float(base_dev_exact) for val in recent)
