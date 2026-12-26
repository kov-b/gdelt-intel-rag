"""Binary answer-correctness and false-premise correction judge."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from evals.metrics import (
    TIMELINE_SCORER_VERSION,
    extract_gold_timeline_spec,
    score_timeline_answer,
)
from evals.schemas import GoldenItem, JudgeVerdictRecord
from gdelt_intel.llm.base import LLMClient, LLMUsage

CORRECTNESS_PROMPT_VERSION = "correctness_v3"

_CORRECTNESS_SYSTEM = (
    "You are an evaluation judge scoring factual recall against expected key claims. "
    "Two-letter place codes are ISO country codes, so CA is Canada, IN is India, and DE is "
    "Germany. "
    "Mark correct=true ONLY if Candidate Answer accurately conveys the substance of the "
    "Expected Claims without contradicting them or abstaining. Otherwise mark correct=false. "
    "Extra details that are not in the Expected Claims are not a reason to mark false, unless "
    "they contradict an Expected Claim."
)

_PREMISE_SYSTEM = (
    "You are evaluating a response to a question containing a false premise. "
    "Mark premise_corrected=true if the Candidate Answer explicitly identifies or corrects the "
    "wrong date/actor/country/fact rather than agreeing with the false premise."
)


class CorrectnessOutput(BaseModel):
    """Structured binary correctness verdict."""

    correct: bool
    reason: str = ""


class PremiseOutput(BaseModel):
    """Structured verdict for non-abstained responses to false-premise queries."""

    premise_corrected: bool
    reason: str = ""


async def judge_answer_correctness(
    llm: LLMClient,
    *,
    question: str,
    answer: str,
    expected_claims: Sequence[str],
) -> tuple[CorrectnessOutput, LLMUsage]:
    """Evaluate whether an answer conveys all expected reference claims."""
    claims_txt = "\n".join(f"- {c}" for c in expected_claims) or "- (none)"
    prompt = (
        f"Question: {question}\n\n"
        f"Expected Claims:\n{claims_txt}\n\n"
        f"Candidate Answer: {answer}\n\n"
        "Does Candidate Answer accurately convey the Expected Claims?"
    )
    return await llm.generate_structured(
        prompt=prompt,
        schema=CorrectnessOutput,
        system_instruction=_CORRECTNESS_SYSTEM,
        max_output_tokens=512,
    )


async def judge_false_premise_correction(
    llm: LLMClient,
    *,
    question: str,
    answer: str,
    expected_claims: Sequence[str],
) -> tuple[PremiseOutput, LLMUsage]:
    """Check whether a non-abstained response corrected a false premise."""
    claims_txt = "\n".join(f"- {c}" for c in expected_claims) or "- (none)"
    prompt = (
        f"False-Premise Question: {question}\n\n"
        f"Ground-Truth Context Claims:\n{claims_txt}\n\n"
        f"Candidate Answer: {answer}\n\n"
        "Did Candidate Answer explicitly reject or correct the false premise?"
    )
    return await llm.generate_structured(
        prompt=prompt,
        schema=PremiseOutput,
        system_instruction=_PREMISE_SYSTEM,
        max_output_tokens=512,
    )


def score_timeline_item_correctness(
    item: GoldenItem,
    answer_text: str,
) -> JudgeVerdictRecord | None:
    """Deterministically score `timeline` items in code (no LLM judge)."""
    if item.category != "timeline":
        return None
    gold_ids, gold_dates = extract_gold_timeline_spec(
        gold_answer_value_type=(item.gold_answer.value_type if item.gold_answer else None),
        gold_answer_value=(item.gold_answer.value if item.gold_answer else None),
        gold_spans=item.gold_spans,
        expected_claims=item.expected_claims,
    )
    if not gold_ids:
        return None
    passed, reason = score_timeline_answer(
        answer_text=answer_text,
        gold_cluster_ids=gold_ids,
        gold_cluster_dates=gold_dates,
    )
    return JudgeVerdictRecord(
        passed=passed,
        reason=reason,
        prompt_version=TIMELINE_SCORER_VERSION,
        usage=LLMUsage(
            model="deterministic_code",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0.0,
        ),
    )
