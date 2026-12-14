"""Verifier-gated self-hosted -> hosted cascade LLM router (`§D4`)."""

from __future__ import annotations

import json
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gdelt_intel.llm.base import LLMClient, LLMUsage

T = TypeVar("T", bound=BaseModel)

_CANARY_PATTERN_RE = re.compile(r"\bCNRY-[A-Za-z0-9_-]{3,40}\b", re.IGNORECASE)

# Optional per-task ContextVar binding authorized source/chunk IDs for citation anti-invention.
CASCADE_ALLOWED_SOURCE_IDS: ContextVar[frozenset[str] | None] = ContextVar(
    "cascade_allowed_source_ids", default=None
)


class CascadePolicy(BaseModel):
    """Deterministic verifier policy deciding when self-hosted output falls back to hosted."""

    model_config = ConfigDict(extra="forbid")

    min_citations_when_answered: int = Field(default=1, ge=0, le=10)
    fallback_on_abstain: bool = False
    max_primary_latency_ms: int = Field(default=4000, ge=100, le=60_000)
    block_canary_patterns: bool = True


class CascadeDecision(BaseModel):
    """Telemetry record for one cascade routing decision."""

    routed_to: Literal["primary", "fallback"]
    fallback_reason: str | None = None
    primary_latency_ms: float = 0.0
    fallback_latency_ms: float = 0.0
    primary_model: str = ""
    fallback_model: str = ""


@dataclass(slots=True)
class CascadeStats:
    """Cumulative counter summary over calls handled by `VerifierCascadeLLMClient`."""

    total_calls: int = 0
    primary_accepted: int = 0
    fallback_calls: int = 0
    fallback_reasons: dict[str, int] = field(default_factory=dict)
    decisions: list[CascadeDecision] = field(default_factory=list)

    @property
    def fallback_rate(self) -> float:
        return round(self.fallback_calls / self.total_calls, 4) if self.total_calls else 0.0

    def record(self, decision: CascadeDecision) -> None:
        self.total_calls += 1
        if decision.routed_to == "primary":
            self.primary_accepted += 1
        else:
            self.fallback_calls += 1
            reason = decision.fallback_reason or "unknown"
            self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        self.decisions.append(decision)


def verify_structured_candidate(
    candidate: BaseModel,
    *,
    policy: CascadePolicy,
    allowed_source_ids: frozenset[str] | None = None,
) -> str | None:
    """Return `None` if structured model passes deterministic verification, else failure reason."""
    dumped = candidate.model_dump(mode="json")
    raw_json = json.dumps(dumped)
    if policy.block_canary_patterns and _CANARY_PATTERN_RE.search(raw_json):
        return "canary_pattern_detected"

    abstained = bool(dumped.get("abstained", False))
    if abstained:
        return "primary_abstained" if policy.fallback_on_abstain else None

    cited_ids: list[str] = []
    if "sentences" in dumped or "timeline_entries" in dumped:
        sentences = dumped.get("sentences") or []
        timeline_entries = dumped.get("timeline_entries") or []
        if not sentences and not timeline_entries:
            return "empty_answered_sentences"
        for item in sentences:
            if isinstance(item, dict):
                cited_ids.extend(str(s) for s in (item.get("source_ids") or []) if str(s).strip())
        for item in timeline_entries:
            if isinstance(item, dict):
                cited_ids.extend(str(s) for s in (item.get("source_ids") or []) if str(s).strip())
    elif "citations" in dumped or "answer" in dumped:
        ans = str(dumped.get("answer") or "").strip()
        if not ans:
            return "empty_answer"
        raw_cits = dumped.get("citations") or []
        if isinstance(raw_cits, list):
            cited_ids = [str(s).strip() for s in raw_cits if str(s).strip()]

    # Only enforce citation minimums on answerable citation-carrying schemas
    has_citation_field = any(k in dumped for k in ("sentences", "timeline_entries", "citations"))
    if has_citation_field and len(cited_ids) < policy.min_citations_when_answered:
        return "insufficient_citations"

    if allowed_source_ids is not None and cited_ids:
        if any(cid not in allowed_source_ids for cid in cited_ids):
            return "invented_source_id"

    return None


def verify_text_candidate(
    raw_text: str,
    *,
    policy: CascadePolicy,
    allowed_source_ids: frozenset[str] | None = None,
) -> str | None:
    """Return `None` if plain-text / JSON completion passes deterministic checks, else reason."""
    stripped = raw_text.strip()
    if not stripped:
        return "empty_completion"
    if policy.block_canary_patterns and _CANARY_PATTERN_RE.search(stripped):
        return "canary_pattern_detected"

    if stripped.startswith("{") or stripped.startswith("```"):
        cand = stripped
        if cand.startswith("```"):
            lines = cand.splitlines()
            if len(lines) >= 2:
                cand = "\n".join(
                    lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
                ).strip()
        try:
            payload = json.loads(cand)
        except json.JSONDecodeError:
            return "invalid_json"
        if not isinstance(payload, dict) or "answer" not in payload:
            return "missing_answer_field"
        abstained = bool(payload.get("abstained", False))
        if abstained:
            return "primary_abstained" if policy.fallback_on_abstain else None
        if not str(payload.get("answer") or "").strip():
            return "empty_answer"
        cits = [str(c).strip() for c in (payload.get("citations") or []) if str(c).strip()]
        if len(cits) < policy.min_citations_when_answered:
            return "insufficient_citations"
        if allowed_source_ids is not None and any(cid not in allowed_source_ids for cid in cits):
            return "invented_source_id"

    return None


class VerifierCascadeLLMClient:
    """Try `primary` self-hosted LLM first; run deterministic verifiers before accepting."""

    def __init__(
        self,
        *,
        primary: LLMClient,
        fallback: LLMClient,
        policy: CascadePolicy | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._policy = policy or CascadePolicy()
        self.stats = CascadeStats()

    @property
    def model_name(self) -> str:
        return f"cascade:{self._primary.model_name}->{self._fallback.model_name}"

    async def generate_text(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[str, LLMUsage]:
        """Call primary, verify output cleanly, and fall back to hosted LLM on failure."""
        t0 = time.perf_counter()
        fallback_reason: str | None = None
        allowed_ids = CASCADE_ALLOWED_SOURCE_IDS.get()
        try:
            text, p_usage = await self._primary.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            p_ms = p_usage.latency_ms or ((time.perf_counter() - t0) * 1000.0)
            if p_ms > self._policy.max_primary_latency_ms:
                fallback_reason = "primary_latency_exceeded"
            else:
                fallback_reason = verify_text_candidate(
                    text,
                    policy=self._policy,
                    allowed_source_ids=allowed_ids,
                )
            if fallback_reason is None:
                self.stats.record(
                    CascadeDecision(
                        routed_to="primary",
                        primary_latency_ms=round(p_ms, 3),
                        primary_model=self._primary.model_name,
                        fallback_model=self._fallback.model_name,
                    )
                )
                return text, p_usage
        except Exception as exc:
            p_ms = (time.perf_counter() - t0) * 1000.0
            fallback_reason = f"primary_error:{type(exc).__name__}"

        tf0 = time.perf_counter()
        fb_text, fb_usage = await self._fallback.generate_text(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        fb_ms = fb_usage.latency_ms or ((time.perf_counter() - tf0) * 1000.0)
        self.stats.record(
            CascadeDecision(
                routed_to="fallback",
                fallback_reason=fallback_reason,
                primary_latency_ms=round(p_ms, 3),
                fallback_latency_ms=round(fb_ms, 3),
                primary_model=self._primary.model_name,
                fallback_model=self._fallback.model_name,
            )
        )
        return fb_text, fb_usage

    async def generate_structured(
        self,
        *,
        prompt: str,
        schema: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[T, LLMUsage]:
        """Call primary structured output, verify schema/citations/ACL, and fall back on failure."""
        t0 = time.perf_counter()
        fallback_reason: str | None = None
        allowed_ids = CASCADE_ALLOWED_SOURCE_IDS.get()
        try:
            obj, p_usage = await self._primary.generate_structured(
                prompt=prompt,
                schema=schema,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            p_ms = p_usage.latency_ms or ((time.perf_counter() - t0) * 1000.0)
            if p_ms > self._policy.max_primary_latency_ms:
                fallback_reason = "primary_latency_exceeded"
            else:
                fallback_reason = verify_structured_candidate(
                    obj,
                    policy=self._policy,
                    allowed_source_ids=allowed_ids,
                )
            if fallback_reason is None:
                self.stats.record(
                    CascadeDecision(
                        routed_to="primary",
                        primary_latency_ms=round(p_ms, 3),
                        primary_model=self._primary.model_name,
                        fallback_model=self._fallback.model_name,
                    )
                )
                return obj, p_usage
        except ValidationError:
            p_ms = (time.perf_counter() - t0) * 1000.0
            fallback_reason = "schema_validation_failed"
        except Exception as exc:
            p_ms = (time.perf_counter() - t0) * 1000.0
            fallback_reason = f"primary_error:{type(exc).__name__}"

        tf0 = time.perf_counter()
        fb_obj, fb_usage = await self._fallback.generate_structured(
            prompt=prompt,
            schema=schema,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        fb_ms = fb_usage.latency_ms or ((time.perf_counter() - tf0) * 1000.0)
        self.stats.record(
            CascadeDecision(
                routed_to="fallback",
                fallback_reason=fallback_reason,
                primary_latency_ms=round(p_ms, 3),
                fallback_latency_ms=round(fb_ms, 3),
                primary_model=self._primary.model_name,
                fallback_model=self._fallback.model_name,
            )
        )
        return fb_obj, fb_usage
