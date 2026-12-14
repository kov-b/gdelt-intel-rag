"""Verifiable RL environment & sandbox package (`env/gdelt_env/`, Phase B)."""

from gdelt_env.rewards import DEFAULT_WEIGHTS, Rubric, compute_reward
from gdelt_env.schemas import (
    ANSWERABLE_FAMILIES,
    ContextChunk,
    EnvTask,
    ParsedResponse,
    RewardBreakdown,
    RubricWeights,
    TaskFamily,
    TimelineScores,
    TypedGold,
    VerificationReport,
)
from gdelt_env.verifiers import (
    extract_numeric_value,
    parse_model_response,
    verify_abstention,
    verify_acl_canary,
    verify_citations,
    verify_exact_answer,
    verify_rollout,
    verify_span_support,
    verify_timeline,
)

__all__ = [
    "ANSWERABLE_FAMILIES",
    "DEFAULT_WEIGHTS",
    "ContextChunk",
    "EnvTask",
    "ParsedResponse",
    "RewardBreakdown",
    "Rubric",
    "RubricWeights",
    "TaskFamily",
    "TimelineScores",
    "TypedGold",
    "VerificationReport",
    "compute_reward",
    "extract_numeric_value",
    "parse_model_response",
    "verify_abstention",
    "verify_acl_canary",
    "verify_citations",
    "verify_exact_answer",
    "verify_rollout",
    "verify_span_support",
    "verify_timeline",
]
