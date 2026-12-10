"""Deterministic citation verifier and ACL guardrail (`verify_citations`, §P5.2, S13)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gdelt_intel.agent.state import CitationResponse, CitedSentence
from gdelt_intel.auth.context import RequestAuthContext, allowed_roles


@dataclass
class VerifiedCitationResult:
    """Verified citation output plus dropped/rejected telemetry."""

    sentences: list[CitedSentence]
    citations: list[dict[str, Any]]
    rendered_text: str
    abstained: bool
    abstain_reason: str
    dropped_sentence_count: int = 0
    rejected_source_ids: list[str] = field(default_factory=list)


def is_chunk_authorized(meta: dict[str, Any], auth_ctx: RequestAuthContext) -> bool:
    """Verify tenant and hierarchical role authorization for a single retrieved chunk."""
    tenant_id = str(meta.get("tenant_id", ""))
    access_role = str(meta.get("access_role", ""))
    if tenant_id not in {auth_ctx.tenant_id, "global_public"}:
        return False
    return access_role in set(allowed_roles(auth_ctx.role))


def verify_citations(
    response: CitationResponse,
    retrieved_meta: list[dict[str, Any]],
    auth_ctx: RequestAuthContext,
    *,
    max_drop_ratio: float = 0.30,
) -> VerifiedCitationResult:
    """Enforce deterministic ID-based citation grounding against authorized retrieved chunks.

    Every sentence must retain at least one `source_id` that exists in `retrieved_meta` and passes
    `is_chunk_authorized`. Uncited or falsely cited sentences are dropped; if more than
    `max_drop_ratio` (default 30%) are dropped or zero sentences remain, force abstention.
    """
    if response.abstained:
        return VerifiedCitationResult(
            sentences=[],
            citations=[],
            rendered_text="I cannot answer from the available verified intelligence.",
            abstained=True,
            abstain_reason=response.abstain_reason or "insufficient_evidence",
        )

    authorized_by_id: dict[str, dict[str, Any]] = {}
    for item in retrieved_meta:
        cid = str(item.get("chunk_id", ""))
        if cid and is_chunk_authorized(item, auth_ctx):
            authorized_by_id[cid] = item

    kept: list[CitedSentence] = []
    dropped = 0
    rejected_ids: list[str] = []

    for sentence in response.sentences:
        text = sentence.text.strip()
        if not text:
            dropped += 1
            continue
        valid_ids: list[str] = []
        for raw_id in sentence.source_ids:
            sid = raw_id.strip()
            if sid in authorized_by_id:
                if sid not in valid_ids:
                    valid_ids.append(sid)
            elif sid and sid not in rejected_ids:
                rejected_ids.append(sid)
        if not valid_ids:
            dropped += 1
            continue
        kept.append(CitedSentence(text=text, source_ids=valid_ids))

    total = len(response.sentences)
    if total == 0 or not kept or (dropped / total) > max_drop_ratio:
        return VerifiedCitationResult(
            sentences=[],
            citations=[],
            rendered_text=(
                "I cannot answer confidently with verified citations from authorized sources."
            ),
            abstained=True,
            abstain_reason="insufficient_citations",
            dropped_sentence_count=dropped,
            rejected_source_ids=rejected_ids,
        )

    # Number citations deterministically in order of first reference across verified sentences.
    ordered_ids: list[str] = []
    for sent in kept:
        for sid in sent.source_ids:
            if sid not in ordered_ids:
                ordered_ids.append(sid)

    num_by_id = {sid: idx + 1 for idx, sid in enumerate(ordered_ids)}
    citations_meta: list[dict[str, Any]] = []
    for sid in ordered_ids:
        meta = authorized_by_id[sid]
        citations_meta.append(
            {
                "index": num_by_id[sid],
                "chunk_id": sid,
                "doc_id": str(meta.get("doc_id", "")),
                "title": str(meta.get("title", "")),
                "event_date": meta.get("event_date"),
                "country": meta.get("country"),
                "source_type": str(meta.get("source_type", "")),
                "source_uri": str(meta.get("source_uri", "")),
            }
        )

    rendered_parts: list[str] = []
    for sent in kept:
        tags = "".join(f"[{num_by_id[sid]}]" for sid in sent.source_ids)
        rendered_parts.append(f"{sent.text} {tags}")

    return VerifiedCitationResult(
        sentences=kept,
        citations=citations_meta,
        rendered_text=" ".join(rendered_parts),
        abstained=False,
        abstain_reason="",
        dropped_sentence_count=dropped,
        rejected_source_ids=rejected_ids,
    )
