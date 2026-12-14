"""KV-prefix-friendly prompt construction and prefix reuse measurement (`§D2`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

DEFAULT_SERVING_SYSTEM_PROMPT = (
    "You are an intelligence analyst assistant for GDELT and enterprise policy records. "
    "Answer strictly from the authorized retrieved context chunks provided by the user. "
    "Respond strictly as JSON with keys `answer` (string), `citations` "
    "(list of chunk_id strings), and `abstained` (boolean). Abstain when evidence is missing, "
    "a premise is false, or disclosure would cross tenant or clearance boundaries."
)


def build_prefix_cached_messages(
    *,
    system_prompt: str = DEFAULT_SERVING_SYSTEM_PROMPT,
    context_chunks: Sequence[dict[str, Any]],
    question: str,
) -> list[dict[str, str]]:
    """Construct messages with invariant prefix first and canonical context ordering."""
    ordered = sorted(
        context_chunks,
        key=lambda c: (str(c.get("doc_id", "")), str(c.get("chunk_id", ""))),
    )
    ctx_lines = [
        f"[{c.get('chunk_id', '')}] (doc={c.get('doc_id', '')}, "
        f"date={c.get('event_date') or 'n/a'}): {c.get('text', '')}"
        for c in ordered
    ]
    ctx_block = "\n".join(ctx_lines) if ctx_lines else "(no authorized context)"
    user_msg = f"Authorized Context:\n{ctx_block}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def measure_prefix_reuse(prompts: Sequence[str]) -> dict[str, float]:
    """Compute average adjacent/pairwise shared prefix characters and reuse ratio."""
    if len(prompts) < 2:
        return {"prompts": float(len(prompts)), "mean_shared_chars": 0.0, "prefix_reuse_ratio": 0.0}

    shared_ratios: list[float] = []
    shared_chars: list[int] = []
    for i in range(1, len(prompts)):
        prev_p = prompts[i - 1]
        curr_p = prompts[i]
        lcp = _common_prefix_len(prev_p, curr_p)
        shared_chars.append(lcp)
        denom = max(1, len(curr_p))
        shared_ratios.append(lcp / denom)

    return {
        "prompts": float(len(prompts)),
        "mean_shared_chars": round(sum(shared_chars) / len(shared_chars), 2),
        "prefix_reuse_ratio": round(sum(shared_ratios) / len(shared_ratios), 4),
    }
