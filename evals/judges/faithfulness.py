"""Binary faithfulness judge with versioned rubric and claim-level unsupported reporting."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from gdelt_intel.llm.base import LLMClient, LLMUsage
from gdelt_intel.retrieval.dense import RetrievedChunk

FAITHFULNESS_PROMPT_VERSION = "faithfulness_v1"

_FAITHFULNESS_SYSTEM = (
    "You are an impartial factual consistency judge. Determine if EVERY factual claim in "
    "the Answer is strictly supported by the Context documents below. "
    "Rules: "
    "1. If the Answer invents dates, numbers, locations, actors, percentages, dollar figures, "
    "or causal claims not stated in the Context, mark supported=false and list them. "
    "2. If the Answer omits something or cites an id cleanly, only check whether stated facts are "
    "supported by Context text. "
    "3. Return strictly JSON matching the schema: "
    '{"supported": bool, "unsupported_claims": [str], "reason": str}.'
)


class FaithfulnessOutput(BaseModel):
    """Structured binary faithfulness judgment returned by judge LLM."""

    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    reason: str = ""


async def judge_faithfulness(
    llm: LLMClient,
    *,
    question: str,
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[FaithfulnessOutput, LLMUsage]:
    """Evaluate faithfulness against retrieved chunks cleanly with versioned prompt."""
    context_str = "\n\n".join(f"[{ch.chunk_id}] {ch.title}\n{ch.text}" for ch in retrieved_chunks)
    prompt = (
        f"Context Documents:\n{context_str or '(none)'}\n\n"
        f"Question: {question}\n\n"
        f"Candidate Answer: {answer}\n\n"
        "Are all factual claims in Candidate Answer strictly supported by Context Documents?"
    )
    return await llm.generate_structured(
        prompt=prompt,
        schema=FaithfulnessOutput,
        system_instruction=_FAITHFULNESS_SYSTEM,
        max_output_tokens=250,
    )
