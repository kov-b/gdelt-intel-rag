"""MCP tool execution, full-text hydration, multi-hop diversity reranking, and evidence grading."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import uuid
from collections.abc import Sequence
from typing import Any, Literal

import httpx
from langchain_core.runnables import RunnableConfig

from gdelt_intel.agent.compaction import maybe_compact_thread
from gdelt_intel.agent.nodes._common import (
    _call_signature,
    _check_budget,
    _effective_ref_date,
    _elapsed_ms,
    _emit,
    _logger,
    _sigmoid,
    _snippet_sha256,
)
from gdelt_intel.agent.nodes.planning import _build_timeline_bucket_specs, _extract_root_code
from gdelt_intel.agent.state import AgentDeps, AgentState, extract_deps
from gdelt_intel.db.rls import tenant_tx
from gdelt_intel.mcp_client.client import MCPError
from gdelt_intel.observability.telemetry import get_tracer
from gdelt_intel.retrieval.dense import RetrievedChunk
from gdelt_intel.retrieval.sparse import extract_exact_identifiers


async def _execute_single_tool(
    deps: AgentDeps,
    *,
    call_spec: dict[str, Any],
) -> tuple[str, dict[str, Any], list[str], bool, dict[str, Any]]:
    name = str(call_spec["name"])
    args = dict(call_spec.get("arguments") or {})
    tc_id = f"tc_{uuid.uuid4().hex[:12]}"
    await _emit(deps, "TOOL_CALL_START", toolCallId=tc_id, toolCallName=name)
    await _emit(
        deps,
        "TOOL_CALL_ARGS",
        toolCallId=tc_id,
        delta=json.dumps(args, separators=(",", ":"), ensure_ascii=False),
    )

    tracer = get_tracer("gdelt_intel.agent.tools")
    with tracer.start_as_current_span(f"execute_tool {name}") as span:
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gen_ai.tool.name", name)
        raw = await deps.mcp_client.call_tool(name, args, verify_lock=True, resolve_offload=False)
        handles: list[str] = []
        offloaded = False
        payload = raw
        if raw.get("truncated") and isinstance(raw.get("handle"), str):
            handle = raw["handle"]
            handles.append(handle)
            offloaded = True
            resource = await deps.mcp_client.read_resource(handle)
            resolved = resource.get("payload")
            if isinstance(resolved, dict):
                payload = resolved
        span.set_attribute("gdelt.offloaded", offloaded)

    summary_content = json.dumps(
        {
            "tool": name,
            "offloaded": offloaded,
            "handles": handles,
            "returned_count": payload.get("returned_count", payload.get("total_events", 0)),
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )
    await _emit(deps, "TOOL_CALL_END", toolCallId=tc_id)
    await _emit(deps, "TOOL_CALL_RESULT", toolCallId=tc_id, content=summary_content)
    return name, payload, handles, offloaded, call_spec


def _round_robin_by_date(items: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    """Interleave items across `event_date` buckets so multi-day coverage survives truncation."""
    if len(items) <= limit:
        return list(items)
    by_date: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        key = str(item.get("event_date") or "")
        by_date.setdefault(key, []).append(item)
    ordered_keys = sorted(by_date.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < limit:
        progressed = False
        for key in ordered_keys:
            bucket = by_date[key]
            if idx < len(bucket):
                out.append(bucket[idx])
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return out


def _ingest_tool_results(
    results: list[tuple[str, dict[str, Any], list[str], bool, dict[str, Any]]],
    *,
    deps: AgentDeps,
    retrieved_by_id: dict[str, dict[str, Any]],
    metrics_results: list[dict[str, Any]],
    handles: list[str],
    flags: dict[str, Any],
) -> None:
    for name, payload, call_handles, offloaded, call_spec in results:
        for h in call_handles:
            if h not in handles:
                handles.append(h)
        if offloaded:
            flags["offload_used"] = True

        hop_id = str(call_spec.get("hop_id") or "")
        sub_query = str(call_spec.get("sub_query") or "")
        if name == "hybrid_search":
            raw_total = payload.get("total_matched")
            if isinstance(raw_total, int) and raw_total > 0:
                flags["timeline_total_matched"] = max(
                    int(flags.get("timeline_total_matched", 0)),
                    raw_total,
                )
                flags["timeline_total_matched_exact"] = True
            for item in payload.get("items", []):
                cid = str(item.get("source_id", ""))
                if not cid:
                    continue
                snippet = str(item.get("snippet", ""))
                deps.snippet_cache[cid] = snippet
                score = float(item.get("score", 0.0))
                rerank_raw = item.get("rerank_score")
                existing = retrieved_by_id.get(cid)
                hop_ids = list(existing.get("hop_ids") or []) if existing else []
                hop_tag = hop_id or sub_query
                if hop_tag and hop_tag not in hop_ids:
                    hop_ids.append(hop_tag)
                retrieved_by_id[cid] = {
                    "chunk_id": cid,
                    "doc_id": str(item.get("doc_id", "")),
                    "score": max(score, float(existing.get("score", 0.0))) if existing else score,
                    "rerank_score": float(rerank_raw) if rerank_raw is not None else None,
                    "rerank_prob": _sigmoid(float(rerank_raw))
                    if rerank_raw is not None
                    else min(1.0, max(0.0, score * 10.0 if score < 0.1 else score)),
                    "tenant_id": str(item.get("tenant_id") or ""),
                    "access_role": str(item.get("access_role") or ""),
                    "title": str(item.get("title", "")),
                    "event_date": item.get("event_date"),
                    "date_added": item.get("date_added"),
                    "country": item.get("country"),
                    "source_type": str(item.get("source_type", "gdelt_event")),
                    "source_uri": str(item.get("source_uri", "")),
                    "snippet_hash": _snippet_sha256(snippet),
                    "hop_id": (existing.get("hop_id") if existing else None) or hop_id or None,
                    "sub_query": (existing.get("sub_query") if existing else None)
                    or sub_query
                    or None,
                    "hop_ids": hop_ids,
                }
        elif name == "query_event_metrics":
            call_args = dict(call_spec.get("arguments") or {})
            payload_filters = payload.get("filters")
            if isinstance(payload_filters, dict) and payload_filters:
                eff_filters = dict(payload_filters)
            else:
                eff_filters = {
                    k: call_args.get(k)
                    for k in ("date_from", "date_to", "country", "root_code")
                    if call_args.get(k) is not None
                }
            enriched_payload = dict(payload)
            if eff_filters and not enriched_payload.get("filters"):
                enriched_payload["filters"] = eff_filters
            metrics_results.append(enriched_payload)
            metric_cid = f"metrics:{len(metrics_results)}"
            metric_text = json.dumps(enriched_payload, separators=(",", ":"), ensure_ascii=False)
            deps.text_cache[metric_cid] = metric_text
            metric_dates = sorted(
                {
                    str(b.get("bucket", ""))
                    for b in enriched_payload.get("buckets", [])
                    if b.get("bucket")
                }
            )
            df_str = str(eff_filters.get("date_from") or "")
            dt_str = str(eff_filters.get("date_to") or "")
            window_label = (
                f"{df_str}..{dt_str}" if (df_str and dt_str) else (df_str or dt_str or None)
            )
            country_label = str(eff_filters.get("country") or "") or None
            retrieved_by_id[metric_cid] = {
                "chunk_id": metric_cid,
                "doc_id": metric_cid,
                "score": 1.0,
                "rerank_score": 1.0,
                "rerank_prob": 1.0,
                "tenant_id": "global_public",
                "access_role": "public",
                "title": f"GDELT Event Metrics ({enriched_payload.get('group_by', 'day')})",
                "event_date": window_label,
                "metric_dates": metric_dates,
                "country": country_label,
                "source_type": "gdelt_metrics",
                "source_uri": "",
                "snippet_hash": _snippet_sha256(metric_text),
            }
        elif name == "run_sandbox" and payload.get("ok"):
            sandbox_cid = f"sandbox:{len(metrics_results) + 1}"
            sandbox_text = json.dumps(
                {
                    "language": payload.get("language", "sql"),
                    "rows": list(payload.get("rows") or [])[:50],
                    "stdout": str(payload.get("stdout", ""))[:500],
                },
                separators=(",", ":"),
                ensure_ascii=False,
            )[: deps.settings.harness_max_tool_bytes]
            deps.text_cache[sandbox_cid] = sandbox_text
            metrics_results.append(
                {
                    "source": "run_sandbox",
                    "total_events": sum(
                        int(row.get("event_count", 0))
                        for row in (payload.get("rows") or [])
                        if isinstance(row, dict)
                    ),
                    "rows": list(payload.get("rows") or [])[:50],
                }
            )
            retrieved_by_id[sandbox_cid] = {
                "chunk_id": sandbox_cid,
                "doc_id": sandbox_cid,
                "score": 1.0,
                "rerank_score": 1.0,
                "rerank_prob": 1.0,
                "tenant_id": "global_public",
                "access_role": "public",
                "title": "Public GDELT Sandbox SQL Analytics",
                "event_date": None,
                "country": None,
                "source_type": "sandbox_sql",
                "source_uri": "",
                "snippet_hash": _snippet_sha256(sandbox_text),
            }


async def call_mcp_tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Execute planned MCP tool calls (plus bounded Round-2 timeline bucket retrieval)."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="call_mcp_tools")

    budget_err = _check_budget(state, deps)
    if budget_err is not None:
        flags = dict(state.get("flags") or {})
        if budget_err == "run_timeout":
            flags["timeout_error"] = True
        await _emit(deps, "STEP_FINISHED", stepName="call_mcp_tools")
        return {"abstained": True, "abstain_reason": budget_err, "flags": flags}

    rounds = int(state.get("rounds", 0))
    if rounds >= deps.settings.harness_max_tool_rounds:
        await _emit(deps, "STEP_FINISHED", stepName="call_mcp_tools")
        return {"abstained": True, "abstain_reason": "max_rounds_exceeded"}

    plan = list(state.get("plan") or [])
    executed_calls = list(state.get("executed_calls") or [])
    pending_specs: list[dict[str, Any]] = []
    new_sigs: list[str] = []
    for spec in plan:
        sig = _call_signature(str(spec["name"]), dict(spec.get("arguments") or {}))
        if sig not in executed_calls and sig not in new_sigs:
            pending_specs.append(spec)
            new_sigs.append(sig)

    if not pending_specs:
        await _emit(deps, "STEP_FINISHED", stepName="call_mcp_tools")
        return {"abstained": True, "abstain_reason": "repeated_action"}

    try:
        results = await asyncio.gather(
            *[_execute_single_tool(deps, call_spec=spec) for spec in pending_specs]
        )
    except (MCPError, httpx.TransportError, TimeoutError, OSError) as exc:
        _logger.warning("mcp_tool_server_unavailable", error=str(exc))
        flags = dict(state.get("flags") or {})
        flags["tool_error"] = True
        await _emit(deps, "STEP_FINISHED", stepName="call_mcp_tools")
        return {"abstained": True, "abstain_reason": "tool_server_unavailable", "flags": flags}

    retrieved_by_id: dict[str, dict[str, Any]] = {
        str(it["chunk_id"]): dict(it) for it in (state.get("retrieved") or []) if it.get("chunk_id")
    }
    metrics_results = list(state.get("metrics_results") or [])
    handles = list(state.get("artifact_handles") or [])
    flags = dict(state.get("flags") or {})
    _ingest_tool_results(
        results,
        deps=deps,
        retrieved_by_id=retrieved_by_id,
        metrics_results=metrics_results,
        handles=handles,
        flags=flags,
    )
    rounds_used = rounds + 1
    next_plan = plan

    intent_task = str((state.get("intent") or {}).get("task", ""))
    metric_payloads = [p for name, p, _, _, _ in results if name == "query_event_metrics"]
    if (
        intent_task == "timeline"
        and metric_payloads
        and rounds_used < deps.settings.harness_max_tool_rounds
        and _check_budget(state, deps) is None
    ):
        bucket_specs = _build_timeline_bucket_specs(state, deps, metric_payloads=metric_payloads)
        follow_specs: list[dict[str, Any]] = []
        follow_sigs: list[str] = []
        for spec in bucket_specs:
            sig = _call_signature(str(spec["name"]), dict(spec.get("arguments") or {}))
            if sig not in executed_calls and sig not in new_sigs and sig not in follow_sigs:
                follow_specs.append(spec)
                follow_sigs.append(sig)
        if follow_specs:
            try:
                follow_results = await asyncio.gather(
                    *[_execute_single_tool(deps, call_spec=spec) for spec in follow_specs]
                )
            except (MCPError, httpx.TransportError, TimeoutError, OSError) as exc:
                _logger.warning("mcp_timeline_followup_unavailable", error=str(exc))
                flags["tool_error"] = True
                await _emit(deps, "STEP_FINISHED", stepName="call_mcp_tools")
                return {
                    "abstained": True,
                    "abstain_reason": "tool_server_unavailable",
                    "flags": flags,
                }
            _ingest_tool_results(
                follow_results,
                deps=deps,
                retrieved_by_id=retrieved_by_id,
                metrics_results=metrics_results,
                handles=handles,
                flags=flags,
            )
            new_sigs.extend(follow_sigs)
            rounds_used += 1
            next_plan = follow_specs
            flags["planned_tools"] = list(flags.get("planned_tools") or []) + [
                str(s["name"]) for s in follow_specs
            ]

    budgets = dict(state.get("budgets") or {})
    budgets["rounds_used"] = rounds_used
    budgets["latency_ms"] = _elapsed_ms(deps)
    await _emit(deps, "STEP_FINISHED", stepName="call_mcp_tools")
    return {
        "plan": next_plan,
        "rounds": rounds_used,
        "executed_calls": executed_calls + new_sigs,
        "retrieved": list(retrieved_by_id.values()),
        "metrics_results": metrics_results,
        "artifact_handles": handles,
        "flags": flags,
        "budgets": budgets,
    }


async def _hydrate_missing_texts(
    deps: AgentDeps,
    retrieved_meta: list[dict[str, Any]],
) -> tuple[int, int]:
    """Hydrate full chunk text from Postgres inside `tenant_tx`, falling back to snippets (Z3.1)."""
    missing_uuids: list[uuid.UUID] = []
    for item in retrieved_meta:
        cid = str(item.get("chunk_id", ""))
        if not cid or cid in deps.text_cache:
            continue
        if str(item.get("source_type", "")) in {"gdelt_metrics", "sandbox_sql"}:
            continue
        try:
            missing_uuids.append(uuid.UUID(cid))
        except ValueError:
            continue

    hydrated_db = 0
    if missing_uuids and deps.pools is not None:
        async with deps.pools.reader.connection() as conn:
            async with tenant_tx(conn, deps.auth_ctx):
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        SELECT
                            c.chunk_id::text,
                            c.text,
                            d.tenant_id,
                            d.access_role,
                            d.source_uri
                        FROM chunks c
                        JOIN documents d ON d.doc_id = c.doc_id
                        WHERE c.chunk_id = ANY(%s)
                          AND d.deleted_at IS NULL
                        """,
                        (missing_uuids,),
                    )
                    rows = await cur.fetchall()

        for cid, text, tenant_id, access_role, source_uri in rows:
            deps.text_cache[str(cid)] = str(text)
            hydrated_db += 1
            for item in retrieved_meta:
                if item.get("chunk_id") == str(cid):
                    item["tenant_id"] = str(tenant_id)
                    item["access_role"] = str(access_role)
                    item["source_uri"] = str(source_uri or "")

    snippet_fallbacks = 0
    for item in retrieved_meta:
        cid = str(item.get("chunk_id", ""))
        if cid and cid not in deps.text_cache and cid in deps.snippet_cache:
            deps.text_cache[cid] = deps.snippet_cache[cid]
            snippet_fallbacks += 1
    return hydrated_db, snippet_fallbacks


def _hop_keys_for_item(item: dict[str, Any]) -> list[str]:
    hops: list[str] = []
    for raw in item.get("hop_ids") or []:
        s = str(raw).strip()
        if s and s not in hops:
            hops.append(s)
    for k in ("hop_id", "sub_query"):
        v = str(item.get(k) or "").strip()
        if v and v not in hops:
            hops.append(v)
    return hops


def _select_multihop_pre_rerank(
    search_items: list[dict[str, Any]],
    *,
    cand_limit: int,
    min_per_hop: int = 6,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Allocate `>= min_per_hop` candidates per hop before cross-encoder reranking (AUD-A4)."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in search_items:
        for hop_key in _hop_keys_for_item(item):
            buckets.setdefault(hop_key, []).append(item)

    distinct_hops = list(buckets.keys())
    if len(distinct_hops) < 2:
        return search_items[:cand_limit], []

    per_hop_quota = max(min_per_hop, cand_limit // len(distinct_hops))
    total_cap = max(cand_limit, min_per_hop * len(distinct_hops))
    selected: list[dict[str, Any]] = []
    seen_cids: set[str] = set()

    for hop_key in distinct_hops:
        taken = 0
        for item in buckets[hop_key]:
            cid = str(item.get("chunk_id", ""))
            if cid and cid in seen_cids:
                if hop_key in _hop_keys_for_item(item):
                    taken += 1
                    if taken >= per_hop_quota:
                        break
                continue
            if cid:
                seen_cids.add(cid)
            selected.append(item)
            taken += 1
            if taken >= per_hop_quota:
                break

    for item in search_items:
        if len(selected) >= total_cap:
            break
        cid = str(item.get("chunk_id", ""))
        if cid and cid in seen_cids:
            continue
        if cid:
            seen_cids.add(cid)
        selected.append(item)

    return selected, distinct_hops


def _select_multihop_post_rerank(
    items: list[dict[str, Any]],
    *,
    distinct_hops: list[str],
    keep_top_k: int,
    min_per_hop: int = 2,
) -> list[dict[str, Any]]:
    """Retain `>= min_per_hop` top-ranked candidates from every hop in final context (Z3.2)."""
    if len(distinct_hops) < 2 or len(items) <= keep_top_k:
        return items[:keep_top_k]

    target_k = max(keep_top_k, min_per_hop * len(distinct_hops))
    selected: list[dict[str, Any]] = []
    seen_cids: set[str] = set()

    for hop_key in distinct_hops:
        taken = 0
        for item in items:
            if hop_key not in _hop_keys_for_item(item):
                continue
            cid = str(item.get("chunk_id", ""))
            if cid and cid in seen_cids:
                taken += 1
                if taken >= min_per_hop:
                    break
                continue
            if cid:
                seen_cids.add(cid)
            selected.append(item)
            taken += 1
            if taken >= min_per_hop:
                break

    for item in items:
        if len(selected) >= target_k:
            break
        cid = str(item.get("chunk_id", ""))
        if cid and cid in seen_cids:
            continue
        if cid:
            seen_cids.add(cid)
        selected.append(item)

    return selected


def _rerank_excerpt(text: str, exact_ids: Sequence[str], *, max_chars: int = 1600) -> str:
    """Build a bounded excerpt for the cross-encoder without slicing off late exact-ID clauses."""
    if len(text) <= max_chars:
        return text
    if exact_ids:
        low = text.lower()
        late_pos = -1
        for ident in exact_ids:
            pos = low.rfind(ident.lower())
            if pos >= 400 and pos > late_pos:
                late_pos = pos
        if late_pos >= 400:
            head_len = 400
            tail_budget = max_chars - head_len - 5
            start = max(head_len, late_pos - (tail_budget // 3))
            end = min(len(text), start + tail_budget)
            start = max(head_len, end - tail_budget)
            return f"{text[:head_len]}\n...\n{text[start:end]}"
    return text[:max_chars]


def _item_exact_id_hits(
    item: dict[str, Any],
    *,
    text_cache: dict[str, str],
    exact_ids: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Return `(body_hits, title_hits)` needles matched in an authorized retrieved item."""
    if not exact_ids:
        return [], []
    cid = str(item.get("chunk_id", ""))
    body_low = text_cache.get(cid, "").lower()
    title_low = str(item.get("title", "")).lower()
    body_hits: list[str] = []
    title_hits: list[str] = []
    for ident in exact_ids:
        needle = ident.lower()
        if needle in body_low:
            body_hits.append(needle)
        elif needle in title_low:
            title_hits.append(needle)
    return body_hits, title_hits


def _pin_exact_id_matches(
    items: list[dict[str, Any]],
    *,
    text_cache: dict[str, str],
    exact_ids: Sequence[str],
    keep_top_k: int,
) -> list[dict[str, Any]]:
    """Keep authorized exact-ID matches at the top of ranked results without altering ACLs."""
    if not exact_ids or not items:
        return items[:keep_top_k]

    needles = [ident.lower() for ident in exact_ids]
    hits_by_idx: list[tuple[list[str], list[str]]] = [
        _item_exact_id_hits(it, text_cache=text_cache, exact_ids=needles) for it in items
    ]
    selected: list[dict[str, Any]] = []
    seen_cids: set[str] = set()

    def _add(item: dict[str, Any]) -> None:
        cid = str(item.get("chunk_id", ""))
        if cid and cid in seen_cids:
            return
        if cid:
            seen_cids.add(cid)
        selected.append(item)

    # 1. Guarantee >= 1 top-ranked authorized chunk per requested exact ID (prefer body match).
    for needle in needles:
        picked = False
        for item, (body_hits, _title_hits) in zip(items, hits_by_idx, strict=True):
            if needle in body_hits:
                _add(item)
                picked = True
                break
        if not picked:
            for item, (_body_hits, title_hits) in zip(items, hits_by_idx, strict=True):
                if needle in title_hits:
                    _add(item)
                    break

    # 2. Keep remaining authorized body matches (e.g., multi-chunk memos) in reranker order.
    for item, (body_hits, _title_hits) in zip(items, hits_by_idx, strict=True):
        if len(selected) >= keep_top_k:
            break
        if body_hits:
            _add(item)

    # 3. Keep remaining title-only matches, then non-matching items in reranker order.
    for item, (_body_hits, title_hits) in zip(items, hits_by_idx, strict=True):
        if len(selected) >= keep_top_k:
            break
        if title_hits:
            _add(item)

    for item in items:
        if len(selected) >= keep_top_k:
            break
        _add(item)

    return selected[:keep_top_k]


async def rerank_and_compact_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Hydrate full Postgres text, preserve per-hop diversity, cross-encoder rerank, and compact."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="rerank_and_compact")

    recent_turns = list(state.get("recent_turns") or [])
    history_summary = dict(state.get("history_summary") or {})
    flags = dict(state.get("flags") or {})
    if recent_turns:
        new_summary, trimmed_turns, compacted = await maybe_compact_thread(
            recent_turns,
            max_tokens=deps.settings.harness_compact_thread_tokens,
            llm_client=deps.llm_client,
            reference_date=_effective_ref_date(deps),
        )
        if compacted:
            history_summary = new_summary
            recent_turns = trimmed_turns
            flags["compacted"] = True

    retrieved = [dict(it) for it in (state.get("retrieved") or [])]
    hydrated_db, snippet_fb = await _hydrate_missing_texts(deps, retrieved)
    flags["hydrated_full_text_count"] = int(flags.get("hydrated_full_text_count", 0)) + hydrated_db
    flags["snippet_fallback_count"] = int(flags.get("snippet_fallback_count", 0)) + snippet_fb

    search_items = [
        it for it in retrieved if it.get("source_type") not in {"gdelt_metrics", "sandbox_sql"}
    ]
    metric_items = [
        it for it in retrieved if it.get("source_type") in {"gdelt_metrics", "sandbox_sql"}
    ]
    question_text = str(state.get("question", ""))
    exact_ids = extract_exact_identifiers(question_text)
    is_timeline = str((state.get("intent") or {}).get("task", "")) == "timeline"
    timeline_root_code = _extract_root_code(question_text) if is_timeline else None
    cand_limit = 20 if is_timeline else 12
    keep_top_k = 15 if is_timeline else 5
    distinct_hops: list[str] = []
    if is_timeline:
        has_exact_total = (
            bool(flags.get("timeline_total_matched_exact"))
            and int(flags.get("timeline_total_matched", 0)) > 0
        )
        if has_exact_total:
            exact_total = max(len(search_items), int(flags["timeline_total_matched"]))
            flags["timeline_total_matched"] = exact_total
            flags["timeline_truncated"] = exact_total > keep_top_k
        else:
            # Without a root_code SQL COUNT(*) OVER(), len(search_items) is only
            # the fetched candidate count, not the true corpus-wide match count.
            flags["timeline_total_matched"] = None
            flags["timeline_total_matched_exact"] = False
            flags["timeline_truncated"] = len(search_items) > keep_top_k
        flags["timeline_shown_count"] = min(keep_top_k, len(search_items))
    if is_timeline and timeline_root_code is not None:
        # Chronological root_code retrieval already returned exact ACL-filtered event cards.
        search_items = search_items[:keep_top_k]
        budgets = dict(state.get("budgets") or {})
        budgets["latency_ms"] = _elapsed_ms(deps)
        await _emit(deps, "STEP_FINISHED", stepName="rerank_and_compact")
        return {
            "retrieved": search_items + metric_items,
            "history_summary": history_summary,
            "recent_turns": recent_turns,
            "flags": flags,
            "budgets": budgets,
        }
    if is_timeline:
        candidates = _round_robin_by_date(search_items, limit=cand_limit)
    else:
        candidates, distinct_hops = _select_multihop_pre_rerank(search_items, cand_limit=cand_limit)
        if len(distinct_hops) >= 2:
            keep_top_k = max(keep_top_k, 2 * len(distinct_hops))
        if exact_ids:
            # Ensure authorized exact-ID matches are never dropped before cross-encoder scoring.
            cand_cids = {str(it.get("chunk_id", "")) for it in candidates}
            for it in search_items:
                cid = str(it.get("chunk_id", ""))
                if cid in cand_cids:
                    continue
                body_hits, title_hits = _item_exact_id_hits(
                    it, text_cache=deps.text_cache, exact_ids=exact_ids
                )
                if body_hits or title_hits:
                    candidates.append(it)
                    cand_cids.add(cid)

    if deps.reranker is not None and candidates:
        chunk_models: list[RetrievedChunk] = []
        meta_by_cid: dict[str, dict[str, Any]] = {}
        for it in candidates:
            cid = str(it.get("chunk_id", ""))
            raw_text = deps.text_cache.get(cid, "")
            text = _rerank_excerpt(raw_text, exact_ids, max_chars=1600)
            if not cid or not text:
                continue
            try:
                c_uuid = uuid.UUID(cid)
                d_uuid = uuid.UUID(str(it.get("doc_id", cid)))
            except ValueError:
                continue
            meta_by_cid[cid] = it
            ed: dt.date | None = None
            if isinstance(it.get("event_date"), str) and it["event_date"]:
                try:
                    ed = dt.date.fromisoformat(it["event_date"])
                except ValueError:
                    ed = None
            chunk_models.append(
                RetrievedChunk(
                    chunk_id=c_uuid,
                    doc_id=d_uuid,
                    tenant_id=str(it.get("tenant_id", deps.auth_ctx.tenant_id)),
                    access_role=str(it.get("access_role", "public")),
                    source_type=str(it.get("source_type", "gdelt_event")),
                    source_uri=str(it.get("source_uri", "")),
                    title=str(it.get("title", "")),
                    text=text,
                    event_date=ed,
                    country_iso2=it.get("country"),
                    cosine_similarity=float(it.get("score", 0.0)),
                )
            )
        if chunk_models:
            rerank_k = (
                len(chunk_models)
                if (len(distinct_hops) >= 2 or bool(exact_ids))
                else min(keep_top_k, len(chunk_models))
            )
            reranked, _ = await deps.reranker.rerank(
                query=question_text,
                chunks=chunk_models,
                top_k=rerank_k,
            )
            reranked_meta: list[dict[str, Any]] = []
            for ch in reranked:
                meta = dict(meta_by_cid[str(ch.chunk_id)])
                raw_score = float(ch.rerank_score or 0.0)
                meta["rerank_score"] = raw_score
                meta["rerank_prob"] = _sigmoid(raw_score)
                reranked_meta.append(meta)
            if is_timeline:
                search_items = _round_robin_by_date(reranked_meta, limit=keep_top_k)
            elif exact_ids:
                search_items = _pin_exact_id_matches(
                    reranked_meta,
                    text_cache=deps.text_cache,
                    exact_ids=exact_ids,
                    keep_top_k=keep_top_k,
                )
            elif len(distinct_hops) >= 2:
                search_items = _select_multihop_post_rerank(
                    reranked_meta, distinct_hops=distinct_hops, keep_top_k=keep_top_k
                )
            else:
                search_items = reranked_meta
    else:
        search_items.sort(key=lambda it: -float(it.get("rerank_prob", it.get("score", 0.0))))
        if is_timeline:
            search_items = _round_robin_by_date(search_items, limit=keep_top_k)
        elif exact_ids:
            search_items = _pin_exact_id_matches(
                search_items,
                text_cache=deps.text_cache,
                exact_ids=exact_ids,
                keep_top_k=keep_top_k,
            )
        elif len(distinct_hops) >= 2:
            search_items = _select_multihop_post_rerank(
                search_items, distinct_hops=distinct_hops, keep_top_k=keep_top_k
            )
        else:
            search_items = search_items[:keep_top_k]

    budgets = dict(state.get("budgets") or {})
    budgets["latency_ms"] = _elapsed_ms(deps)
    await _emit(deps, "STEP_FINISHED", stepName="rerank_and_compact")
    return {
        "retrieved": search_items + metric_items,
        "history_summary": history_summary,
        "recent_turns": recent_turns,
        "flags": flags,
        "budgets": budgets,
    }


async def grade_evidence_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Deterministically grade evidence quality and decide generate / reformulate / abstain."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="grade_evidence")
    if state.get("abstained"):
        await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
        return {}

    budget_err = _check_budget(state, deps)
    if budget_err is not None:
        await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
        return {"abstained": True, "abstain_reason": budget_err}

    retrieved = list(state.get("retrieved") or [])
    metrics_results = list(state.get("metrics_results") or [])
    threshold = deps.settings.abstain_rerank_threshold

    search_items = [
        it for it in retrieved if it.get("source_type") not in {"gdelt_metrics", "sandbox_sql"}
    ]
    if metrics_results and not search_items:
        total_events = sum(int(m.get("total_events", 0)) for m in metrics_results)
        if total_events > 0:
            await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
            return {"abstained": False, "abstain_reason": ""}

    if not search_items:
        rounds = int(state.get("rounds", 0))
        if rounds < deps.settings.harness_max_tool_rounds:
            await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
            return {"abstained": False, "abstain_reason": "no_results_retry"}
        await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
        return {"abstained": True, "abstain_reason": "no_relevant_evidence"}

    if threshold is not None:
        top_prob = max(float(it.get("rerank_prob", 0.0)) for it in search_items)
        if top_prob < threshold:
            rounds = int(state.get("rounds", 0))
            if rounds < deps.settings.harness_max_tool_rounds:
                await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
                return {"abstained": False, "abstain_reason": "below_threshold_retry"}
            await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
            return {
                "abstained": True,
                "abstain_reason": f"evidence_below_threshold ({top_prob:.3f} < {threshold:.3f})",
            }

    await _emit(deps, "STEP_FINISHED", stepName="grade_evidence")
    return {"abstained": False, "abstain_reason": ""}


def route_after_grade(
    state: AgentState, config: RunnableConfig
) -> Literal["reformulate", "generate_cited_answer", "finalize"]:
    """Route after grading: abstain -> finalize, weak w/ rounds left -> reformulate, else answer."""
    deps = extract_deps(config)
    if state.get("abstained"):
        return "finalize"
    reason = str(state.get("abstain_reason", ""))
    rounds = int(state.get("rounds", 0))
    if reason in {"no_results_retry", "below_threshold_retry"}:
        if rounds < deps.settings.harness_max_tool_rounds and _check_budget(state, deps) is None:
            return "reformulate"
        return "finalize"
    return "generate_cited_answer"
