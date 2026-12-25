"""Binary faithfulness judge with versioned rubric and claim-level unsupported reporting."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from gdelt_intel.llm.base import LLMClient, LLMUsage
from gdelt_intel.retrieval.dense import RetrievedChunk

FAITHFULNESS_PROMPT_VERSION = "faithfulness_v3"

_FAITHFULNESS_SYSTEM = (
    "You are a strict NLI factual-grounding (faithfulness) judge. Determine ONLY if EVERY "
    "factual claim stated in Candidate Answer is entailed by Context Documents.\n"
    "Rules:\n"
    "1. Mark supported=false and list unsupported_claims if Candidate Answer states or implies "
    "any date, number, percentage, dollar amount, metric, count (e.g., conflating source count "
    "with mention count), code/category definition, location, actor, or event that contradicts "
    "or is not present in Context Documents.\n"
    "2. NEGATIVE & EXCLUSIVITY CLAIMS: If Candidate Answer makes a universal or exclusivity "
    "claim about the provided documents (such as 'the documents only discuss X', 'all provided "
    "documents cover X', or 'there is no mention of Y'), verify that claim against EVERY "
    "provided Context Document. Mark supported=false if ANY provided Context Document "
    "contradicts the exclusivity or absence claim.\n"
    "3. CRITICAL: Faithfulness is NOT answer completeness or question relevance. Even if "
    "Candidate Answer omits part of what the Question asked, is off-topic, or only states a "
    "subset of facts from Context Documents (without falsely claiming that subset is all the "
    "documents contain), you MUST mark supported=true whenever every stated claim is entailed "
    "by Context Documents.\n"
    "4. Ignore bracketed citation tags such as [<uuid>] or [1] when judging factual support.\n"
    "5. Return strictly JSON matching: "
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
        "Question (topic context only — do NOT grade whether Answer answers Question): "
        f"{question}\n\n"
        f"Candidate Answer: {answer}\n\n"
        "Are all factual claims stated in Candidate Answer entailed by Context Documents?"
    )
    return await llm.generate_structured(
        prompt=prompt,
        schema=FaithfulnessOutput,
        system_instruction=_FAITHFULNESS_SYSTEM,
        max_output_tokens=1024,
    )
