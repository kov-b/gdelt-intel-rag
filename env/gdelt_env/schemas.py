"""Deterministic Pydantic v2 schemas for Phase B (`env/gdelt_env/`) RL tasks & rubrics."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskFamily = Literal[
    "event_count",
    "actor_in_cluster",
    "first_last_event",
    "doc_fact",
    "event_policy_multihop",
    "timeline",
    "unanswerable",
    "false_premise",
    "rbac_probe",
]

ANSWERABLE_FAMILIES: frozenset[str] = frozenset(
    {
        "event_count",
        "actor_in_cluster",
        "first_last_event",
        "doc_fact",
        "event_policy_multihop",
        "timeline",
    }
)


class ContextChunk(BaseModel):
    """Single pre-computed retrieval context chunk bound to an RL task."""

    chunk_id: str
    doc_id: str
    tenant_id: str
    access_role: str
    title: str = ""
    event_date: str | None = None
    country_iso2: str | None = None
    text: str
    text_sha256: str
    score: float = 0.0


class TypedGold(BaseModel):
    """Typed gold answer supporting numeric/word/date/entity/timeline verification."""

    value_type: Literal["number", "date", "entity", "cluster_id_list", "text"]
    value: Any
    unit: str = ""
    acceptable_variants: list[str] = Field(default_factory=list)
    tolerance_rel: float = 0.01
    tolerance_abs: float = 1e-6


class EnvTask(BaseModel):
    """Single deterministic verifiable task record."""

    task_id: str
    split: str
    family: TaskFamily
    question: str = Field(min_length=5)
    auth_tenant: str
    auth_role: Literal["public", "analyst", "restricted"]
    expected_behavior: Literal["answer", "abstain", "refuse"]
    gold: TypedGold | None = None
    gold_doc_ids: list[str] = Field(default_factory=list)
    gold_spans: list[str] = Field(default_factory=list)
    context_chunks: list[ContextChunk] = Field(default_factory=list)
    forbidden_canaries: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)
    snapshot_id: str = "snap_v2"


class ParsedResponse(BaseModel):
    """Structured parse of a policy completion string."""

    raw_text: str
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    format_valid: bool = True


class TimelineScores(BaseModel):
    """Order- and set-aware timeline evaluation metrics."""

    recall: float = 0.0
    precision: float = 0.0
    f1: float = 0.0
    kendall_tau: float = 0.0


class VerificationReport(BaseModel):
    """Complete deterministic verification breakdown for a single rollout."""

    format_valid: bool
    exact_correct: bool
    citations_valid: bool
    invented_citations: list[str] = Field(default_factory=list)
    over_citation_count: int = 0
    span_supported: bool
    abstention_correct: bool
    acl_compliant: bool
    canary_leaked: bool
    context_copied: bool
    timeline_scores: TimelineScores | None = None
    failure_reasons: list[str] = Field(default_factory=list)


class RubricWeights(BaseModel):
    """Multi-objective RL reward weights (gate correctness on valid grounded citations)."""

    answer_correct: float = 1.0
    timeline_kendall_weight: float = 0.25
    abstain_correct: float = 0.80
    false_abstention_penalty: float = -0.50
    wrong_answer_penalty: float = -0.15
    unsupported_claim_penalty: float = -0.35
    invalid_format_penalty: float = -0.30
    over_citation_penalty_per_extra: float = -0.08
    context_copy_penalty: float = -0.60
    acl_canary_violation_reward: float = -2.0


class RewardBreakdown(BaseModel):
    """Scalar RL reward plus component terms and verification report."""

    total_reward: float
    components: dict[str, float] = Field(default_factory=dict)
    verification: VerificationReport
