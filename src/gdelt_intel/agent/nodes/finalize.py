"""Terminal finalization node stamping freshness SLO warnings, metadata, and cache storage."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from langchain_core.runnables import RunnableConfig

from gdelt_intel.agent.checkpoint import highest_evidence_role
from gdelt_intel.agent.guardrails import classify_abstain_reason
from gdelt_intel.agent.nodes._common import (
    _effective_ref_date,
    _elapsed_ms,
    _emit,
    _logger,
)
from gdelt_intel.agent.nodes.guards import _build_deterministic_cache_intent
from gdelt_intel.agent.state import AgentDeps, AgentState, extract_deps
from gdelt_intel.db.rls import tenant_tx
from gdelt_intel.observability.metrics import record_abstention


def _parse_utc_timestamp(raw: Any) -> dt.datetime | None:
    if isinstance(raw, dt.datetime):
        return raw.astimezone(dt.UTC) if raw.tzinfo else raw.replace(tzinfo=dt.UTC)
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip()
    try:
        parsed = dt.datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return parsed.astimezone(dt.UTC) if parsed.tzinfo else parsed.replace(tzinfo=dt.UTC)
    except ValueError:
        try:
            d = dt.date.fromisoformat(cleaned[:10])
            return dt.datetime.combine(d, dt.time(23, 59, 59), tzinfo=dt.UTC)
        except ValueError:
            return None


async def _resolve_newest_event_ts(
    deps: AgentDeps,
    retrieved: list[dict[str, Any]],
    answer: dict[str, Any],
) -> dt.datetime | None:
    candidates: list[dt.datetime] = []
    cited_chunk_ids = {
        str(c.get("chunk_id", "")) for c in (answer.get("citations") or []) if c.get("chunk_id")
    }
    target_items = [
        it
        for it in retrieved
        if not cited_chunk_ids or str(it.get("chunk_id", "")) in cited_chunk_ids
    ] or retrieved

    for it in target_items:
        ts = _parse_utc_timestamp(it.get("date_added"))
        if ts is not None:
            candidates.append(ts)

    if candidates:
        return max(candidates)

    if deps.pools is not None:
        doc_uuids: list[uuid.UUID] = []
        for it in target_items:
            if str(it.get("source_type", "")) != "gdelt_event":
                continue
            try:
                doc_uuids.append(uuid.UUID(str(it.get("doc_id", ""))))
            except ValueError:
                continue
        if doc_uuids:
            try:
                async with deps.pools.reader.connection() as conn:
                    async with tenant_tx(conn, deps.auth_ctx):
                        async with conn.cursor() as cur:
                            await cur.execute("SET LOCAL statement_timeout = 1000")
                            await cur.execute(
                                """
                                SELECT COALESCE(MAX(e.date_added), MAX(d.ingested_at))
                                FROM documents d
                                LEFT JOIN events e ON e.source_url = d.source_uri
                                WHERE d.doc_id = ANY(%s)
                                """,
                                (doc_uuids,),
                            )
                            row = await cur.fetchone()
                if row and row[0] is not None:
                    parsed = _parse_utc_timestamp(row[0])
                    if parsed is not None:
                        return parsed
            except Exception as exc:
                _logger.debug("freshness_lookup_skipped", error=str(exc))

    for it in target_items:
        ts = _parse_utc_timestamp(it.get("event_date"))
        if ts is not None:
            candidates.append(ts)
        for m_date in it.get("metric_dates") or []:
            m_ts = _parse_utc_timestamp(m_date)
            if m_ts is not None:
                candidates.append(m_ts)
    return max(candidates) if candidates else None


async def finalize_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Stamp `data_as_of`, freshness SLO stale warning, and final latency/budget summary."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="finalize")
    budgets = dict(state.get("budgets") or {})
    budgets["latency_ms"] = _elapsed_ms(deps)

    answer = dict(state.get("answer") or {})
    abstained = bool(state.get("abstained", False))
    reason = str(state.get("abstain_reason") or "")
    if reason == "no_results_retry":
        abstained = True
        reason = "no_relevant_evidence"
    elif reason == "below_threshold_retry":
        abstained = True
        reason = "evidence_below_threshold"

    if abstained:
        has_prior_evidence = bool(
            answer.get("citations") or answer.get("sentences") or answer.get("timeline_entries")
        )
        rendered_refusal = (
            "" if has_prior_evidence else str(answer.get("rendered_text", "")).strip()
        )
        answer = {
            "sentences": [],
            "timeline_entries": [],
            "citations": [],
            "rendered_text": (
                rendered_refusal
                or (
                    "I cannot answer this request from the verified authorized corpus "
                    f"({reason or 'abstained'})."
                )
            ),
        }

    recent_turns = [dict(t) for t in (state.get("recent_turns") or [])]
    retrieved = list(state.get("retrieved") or [])
    cited_chunk_ids = [
        str(c.get("chunk_id", "")) for c in (answer.get("citations") or []) if c.get("chunk_id")
    ]
    retrieved_roles_by_id = {
        str(it.get("chunk_id", "")): str(it.get("access_role") or "public")
        for it in retrieved
        if it.get("chunk_id")
    }
    if abstained:
        turn_ev_role = "public"
    elif cited_chunk_ids:
        turn_ev_role = highest_evidence_role(
            retrieved_roles_by_id.get(cid, "public") for cid in cited_chunk_ids
        )
    elif retrieved:
        turn_ev_role = highest_evidence_role(
            str(it.get("access_role") or "public") for it in retrieved
        )
    else:
        turn_ev_role = "public"

    if recent_turns and recent_turns[-1].get("role") == "user":
        recent_turns[-1]["role_at_time"] = str(
            recent_turns[-1].get("role_at_time") or deps.auth_ctx.role
        )
        recent_turns[-1]["max_evidence_role"] = turn_ev_role
        recent_turns[-1]["cited_chunk_ids"] = list(cited_chunk_ids)

    flags = dict(state.get("flags") or {})
    if not abstained and bool(flags.get("timeline_truncated")):
        shown_count = len(answer.get("timeline_entries") or []) or int(
            flags.get("timeline_shown_count", 15)
        )
        exact_total_raw = flags.get("timeline_total_matched")
        if (
            bool(flags.get("timeline_total_matched_exact"))
            and isinstance(exact_total_raw, int)
            and exact_total_raw > 15
        ):
            total_matched = exact_total_raw
            notice = (
                f"Timeline truncated: showing {shown_count} of {total_matched} matching events "
                "(maximum 15 shown)."
            )
            answer["timeline_total_matched"] = total_matched
        else:
            notice = (
                f"Timeline truncated: showing {shown_count} events; more may match "
                "(maximum 15 shown)."
            )
            answer["timeline_total_matched"] = None
        answer["timeline_truncated"] = True
        answer["timeline_shown_count"] = shown_count
        answer["truncation_notice"] = notice
        existing_rendered = str(answer.get("rendered_text", "")).rstrip()
        if notice not in existing_rendered:
            answer["rendered_text"] = (
                f"{existing_rendered}\n\nNote: {notice}" if existing_rendered else f"Note: {notice}"
            )
    else:
        answer.setdefault("timeline_truncated", False)

    rendered_final = str(answer.get("rendered_text", "")).strip()
    if rendered_final:
        recent_turns.append(
            {
                "role": "assistant",
                "content": rendered_final[:1000],
                "role_at_time": deps.auth_ctx.role,
                "max_evidence_role": turn_ev_role,
                "cited_chunk_ids": list(cited_chunk_ids),
            }
        )

    abstain_reason_type = classify_abstain_reason(reason).value if abstained else ""
    flags["abstain_reason_type"] = abstain_reason_type
    search_items_fin = [
        it for it in retrieved if it.get("source_type") not in {"gdelt_metrics", "sandbox_sql"}
    ]
    rerank_probs = [float(it.get("rerank_prob", 0.0)) for it in search_items_fin]
    rerank_logits = [
        float(it["rerank_score"]) for it in search_items_fin if it.get("rerank_score") is not None
    ]
    flags["confidence_features"] = {
        "top_rerank_prob": round(max(rerank_probs), 6) if rerank_probs else 0.0,
        "mean_rerank_prob": (
            round(sum(rerank_probs) / len(rerank_probs), 6) if rerank_probs else 0.0
        ),
        "top_rerank_logit": round(max(rerank_logits), 6) if rerank_logits else -50.0,
        "citation_support_ratio": float(flags.get("citation_support_ratio", 1.0)),
        "retrieved_count": float(len(retrieved)),
        "has_metrics": 1.0 if state.get("metrics_results") else 0.0,
    }
    if abstained:
        record_abstention(abstain_reason_type or reason)

    existing_as_of = str(state.get("data_as_of") or "").strip()
    now_utc = deps.clock.now()
    data_as_of = (
        existing_as_of
        if (flags.get("cache_hit") and existing_as_of)
        else now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    stale_warning = False
    stale_reason: str | None = None
    newest_event_ts = (
        await _resolve_newest_event_ts(deps, retrieved, answer) if not abstained else None
    )
    if not abstained and newest_event_ts is not None:
        ref_now = (
            dt.datetime.combine(deps.reference_date, dt.time(23, 59, 59), tzinfo=dt.UTC)
            if deps.reference_date is not None
            else now_utc
        )
        age_minutes = max(0.0, (ref_now - newest_event_ts).total_seconds() / 60.0)
        if age_minutes > float(deps.settings.freshness_slo_minutes):
            stale_warning = True
            stale_reason = (
                f"Newest source event ({newest_event_ts.strftime('%Y-%m-%dT%H:%M:%SZ')}) "
                f"is {round(age_minutes)}m old, exceeding the "
                f"{deps.settings.freshness_slo_minutes}m freshness SLO."
            )
    answer["stale_warning"] = stale_warning
    answer["stale_reason"] = stale_reason
    answer["newest_event_at"] = (
        newest_event_ts.strftime("%Y-%m-%dT%H:%M:%SZ") if newest_event_ts is not None else None
    )
    flags["stale_warning"] = stale_warning

    if (
        deps.semantic_cache is not None
        and deps.pools is not None
        and not abstained
        and not flags.get("cache_hit")
        and not flags.get("canary_redacted")
    ):
        store_intent = dict(
            deps.cache_key_intent
            or _build_deterministic_cache_intent(
                str(state.get("question", "")),
                history_summary=state.get("history_summary") or {},
                recent_turns=list(state.get("recent_turns") or []),
                reference_date=_effective_ref_date(deps),
            )
        )
        stored_partition = await deps.semantic_cache.store(
            question=str(state.get("question", "")),
            intent=store_intent,
            auth_ctx=deps.auth_ctx,
            pools=deps.pools,
            answer=answer,
            retrieved=retrieved,
            data_as_of=data_as_of,
        )
        if stored_partition:
            flags["cache_stored"] = True

    await _emit(deps, "STEP_FINISHED", stepName="finalize")
    return {
        "answer": answer,
        "abstained": abstained,
        "abstain_reason": reason,
        "budgets": budgets,
        "flags": flags,
        "recent_turns": recent_turns,
        "data_as_of": data_as_of,
    }
