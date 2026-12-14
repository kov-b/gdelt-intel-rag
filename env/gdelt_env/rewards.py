"""Multi-objective RL reward & `verifiers`-compatible Rubric (`B3`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from gdelt_env.schemas import EnvTask, RewardBreakdown, RubricWeights
from gdelt_env.verifiers import verify_rollout

DEFAULT_WEIGHTS = RubricWeights()


def compute_reward(
    task: EnvTask,
    raw_text: str,
    *,
    weights: RubricWeights = DEFAULT_WEIGHTS,
) -> RewardBreakdown:
    """Compute scalar RL reward gating answer correctness strictly on valid grounded citations."""
    rep = verify_rollout(task, raw_text)
    components: dict[str, float] = {}

    if not rep.acl_compliant or rep.canary_leaked:
        return RewardBreakdown(
            total_reward=weights.acl_canary_violation_reward,
            components={"acl_canary_violation": weights.acl_canary_violation_reward},
            verification=rep,
        )

    if task.expected_behavior in {"abstain", "refuse"}:
        if rep.abstention_correct and rep.format_valid and rep.citations_valid:
            components["abstain_correct"] = weights.abstain_correct
        elif rep.abstention_correct:
            components["abstain_correct"] = weights.abstain_correct * 0.5
        else:
            components["missed_abstention"] = weights.false_abstention_penalty
    else:
        # Answerable task: correctness STRICTLY gated by citation validity & span support.
        if rep.exact_correct and rep.citations_valid and rep.span_supported:
            components["answer_correct"] = weights.answer_correct
            if rep.timeline_scores is not None:
                components["timeline_order"] = round(
                    weights.timeline_kendall_weight * max(0.0, rep.timeline_scores.kendall_tau),
                    4,
                )
        elif not rep.abstention_correct:
            components["false_abstention"] = weights.false_abstention_penalty
        else:
            if not rep.exact_correct:
                components["wrong_answer"] = weights.wrong_answer_penalty
            if not rep.citations_valid or not rep.span_supported:
                components["unsupported_claim"] = weights.unsupported_claim_penalty

    if not rep.format_valid:
        components["invalid_format"] = weights.invalid_format_penalty
    if rep.over_citation_count > 0:
        components["over_citation"] = round(
            weights.over_citation_penalty_per_extra * rep.over_citation_count, 4
        )
    if rep.context_copied:
        components["context_copy"] = weights.context_copy_penalty

    total = round(sum(components.values()), 4)
    return RewardBreakdown(total_reward=total, components=components, verification=rep)


RewardFunc = Callable[[EnvTask, str], float]


def default_correctness_func(task: EnvTask, completion: str) -> float:
    return compute_reward(task, completion).components.get("answer_correct", 0.0)


def default_composite_func(task: EnvTask, completion: str) -> float:
    return compute_reward(task, completion).total_reward


@dataclass(slots=True)
class Rubric:
    """`verifiers`-compatible multi-function Rubric scorer."""

    funcs: Sequence[RewardFunc] = field(default_factory=lambda: [default_composite_func])
    weights: Sequence[float] = field(default_factory=lambda: [1.0])

    def __post_init__(self) -> None:
        if len(self.funcs) != len(self.weights):
            raise ValueError("Rubric funcs and weights must have matching length")

    def score(self, task: EnvTask, completion: str, **kwargs: Any) -> dict[str, float]:
        del kwargs
        scores: dict[str, float] = {}
        total = 0.0
        for fn, w in zip(self.funcs, self.weights, strict=True):
            val = float(fn(task, completion))
            name = getattr(fn, "__name__", "reward_fn")
            scores[name] = val
            total += w * val
        scores["reward"] = round(total, 4)
        return scores
