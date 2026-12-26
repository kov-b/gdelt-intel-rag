"""Cited answer generation, deterministic citation verification, and output sanitization nodes."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from gdelt_intel.agent.guardrails import verify_citations
from gdelt_intel.agent.nodes._common import (
    _SYSTEM_CITED_ANSWER,
    _SYSTEM_MULTIHOP_ANSWER,
    _SYSTEM_TIMELINE_ANSWER,
    _check_budget,
    _elapsed_ms,
    _emit,
    _llm_structured_traced,
    _logger,
    _record_usage_stop_reason,
    _update_budget_tokens,
)
from gdelt_intel.agent.sanitize import extract_allowed_domains, sanitize_output
from gdelt_intel.agent.state import AgentState, CitationResponse, extract_deps
from gdelt_intel.llm.base import StructuredOutputError
from gdelt_intel.llm.resilience import ProviderUnavailableError
from gdelt_intel.retrieval.budget import ContextBudgetPacker
from gdelt_intel.retrieval.dense import RetrievedChunk


async def generate_cited_answer_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Generate structured `CitationResponse` from `<untrusted_document>` wrapped chunks."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="generate_cited_answer")

    budget_err = _check_budget(state, deps)
    if budget_err is not None:
        flags = dict(state.get("flags") or {})
        if budget_err == "run_timeout":
            flags["timeout_error"] = True
        await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
        return {"abstained": True, "abstain_reason": budget_err, "flags": flags}

    retrieved = list(state.get("retrieved") or [])
    if not retrieved:
        await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
        return {"abstained": True, "abstain_reason": "no_relevant_evidence"}

    packer = ContextBudgetPacker(
        max_tokens=deps.settings.harness_max_context_tokens,
        tokenizer_cache_dir=deps.settings.fastembed_cache_dir,
    )
    pack_models: list[RetrievedChunk] = []
    meta_by_cid_ctx: dict[str, dict[str, Any]] = {}
    metric_blocks: list[str] = []
    for item in retrieved:
        cid = str(item.get("chunk_id", ""))
        raw_text = deps.text_cache.get(cid, "")
        if not cid or not raw_text:
            continue
        meta_by_cid_ctx[cid] = item
        if str(item.get("source_type", "")) in {"gdelt_metrics", "sandbox_sql"}:
            hop_attr = f' hop="{item["hop_id"]}"' if item.get("hop_id") else ""
            metric_blocks.append(
                f'<untrusted_document id="{cid}" source_type="{item.get("source_type", "")}" '
                f'date="{item.get("event_date") or ""}" country="{item.get("country") or ""}"'
                f"{hop_attr}>\n{raw_text}\n</untrusted_document>"
            )
            continue
        try:
            c_uuid = uuid.UUID(cid)
            d_uuid = uuid.UUID(str(item.get("doc_id", cid)))
        except ValueError:
            c_uuid = uuid.uuid5(uuid.NAMESPACE_OID, cid)
            d_uuid = c_uuid
            meta_by_cid_ctx[str(c_uuid)] = item
        ed_ctx: dt.date | None = None
        if isinstance(item.get("event_date"), str) and item["event_date"]:
            try:
                ed_ctx = dt.date.fromisoformat(item["event_date"])
            except ValueError:
                ed_ctx = None
        pack_models.append(
            RetrievedChunk(
                chunk_id=c_uuid,
                doc_id=d_uuid,
                tenant_id=str(item.get("tenant_id", deps.auth_ctx.tenant_id)),
                access_role=str(item.get("access_role", "public")),
                source_type=str(item.get("source_type", "gdelt_event")),
                source_uri=str(item.get("source_uri", "")),
                title=str(item.get("title", "")),
                text=raw_text,
                event_date=ed_ctx,
                country_iso2=item.get("country"),
                cosine_similarity=float(item.get("score", 0.0)),
            )
        )

    metrics_tokens = sum(max(1, packer.count_tokens(b)) for b in metric_blocks)
    chunk_budget = max(128, deps.settings.harness_max_context_tokens - metrics_tokens)
    packed_chunks = packer.pack(pack_models, max_tokens=chunk_budget)

    doc_blocks: list[str] = list(metric_blocks)
    distinct_ctx_hops: set[str] = set()
    for pch in packed_chunks:
        cid_str = str(pch.chunk_id)
        item = meta_by_cid_ctx.get(cid_str, {})
        orig_cid = str(item.get("chunk_id") or cid_str)
        hop_label = str(item.get("hop_id") or "")
        if hop_label:
            distinct_ctx_hops.add(hop_label)
        hop_attr = f' hop="{hop_label}"' if hop_label else ""
        src_type = str(item.get("source_type", pch.source_type))
        doc_blocks.append(
            f'<untrusted_document id="{orig_cid}" source_type="{src_type}" '
            f'date="{item.get("event_date") or ""}" country="{item.get("country") or ""}"'
            f"{hop_attr}>\n{pch.text}\n</untrusted_document>"
        )

    if not doc_blocks:
        await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
        return {"abstained": True, "abstain_reason": "empty_document_context"}

    question = str(state.get("question", ""))
    prompt = f"Question: {question}\n\nEvidence:\n" + "\n\n".join(doc_blocks)
    budgets = dict(state.get("budgets") or {})
    flags = dict(state.get("flags") or {})
    task = str((state.get("intent") or {}).get("task", "lookup"))
    if task == "timeline":
        sys_instruction = _SYSTEM_TIMELINE_ANSWER
    elif len(distinct_ctx_hops) >= 2:
        sys_instruction = _SYSTEM_MULTIHOP_ANSWER
    else:
        sys_instruction = _SYSTEM_CITED_ANSWER
    max_out_tokens = 2600 if task == "timeline" else 1000

    if deps.llm_client is None:
        await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
        return {"abstained": True, "abstain_reason": "no_llm_client"}

    try:
        cited_resp, usage = await _llm_structured_traced(
            deps,
            prompt=prompt,
            schema=CitationResponse,
            system_instruction=sys_instruction,
            temperature=0.0,
            max_output_tokens=max_out_tokens,
        )
        budgets = _update_budget_tokens(
            budgets,
            usage.input_tokens,
            usage.output_tokens,
            thinking_tokens=usage.thinking_tokens,
            cached_input_tokens=usage.cached_input_tokens,
        )
        flags = _record_usage_stop_reason(flags, usage)
    except StructuredOutputError as exc:
        _logger.warning("generate_cited_answer_structured_error", error=str(exc), kind=exc.kind)
        if exc.usage is not None:
            budgets = _update_budget_tokens(
                budgets,
                exc.usage.input_tokens,
                exc.usage.output_tokens,
                thinking_tokens=exc.usage.thinking_tokens,
                cached_input_tokens=exc.usage.cached_input_tokens,
            )
            flags = _record_usage_stop_reason(flags, exc.usage)
        if exc.kind == "max_tokens":
            flags["cutoff_answer"] = True
            reason_code = "max_tokens_cutoff"
        elif exc.kind == "refusal":
            flags["refusal_answer"] = True
            reason_code = "model_refusal"
        else:
            flags["schema_error"] = True
            reason_code = "schema_error"
        await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
        return {
            "abstained": True,
            "abstain_reason": reason_code,
            "budgets": budgets,
            "flags": flags,
        }
    except ProviderUnavailableError as exc:
        _logger.warning("generate_cited_answer_provider_unavailable", error=str(exc))
        flags["provider_error"] = True
        await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
        return {
            "abstained": True,
            "abstain_reason": "provider_unavailable",
            "budgets": budgets,
            "flags": flags,
        }
    except Exception as exc:
        _logger.warning("generate_cited_answer_failed", error=str(exc))
        if isinstance(exc, (ValidationError, json.JSONDecodeError)):
            flags["schema_error"] = True
            reason_code = "schema_error"
        else:
            flags["provider_error"] = True
            reason_code = "generation_error"
        await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
        return {
            "abstained": True,
            "abstain_reason": reason_code,
            "budgets": budgets,
            "flags": flags,
        }

    budgets["latency_ms"] = _elapsed_ms(deps)
    await _emit(deps, "STEP_FINISHED", stepName="generate_cited_answer")
    return {
        "answer": cited_resp.model_dump(mode="json"),
        "abstained": cited_resp.abstained,
        "abstain_reason": cited_resp.abstain_reason or "",
        "budgets": budgets,
        "flags": flags,
    }


async def verify_citations_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Deterministically verify every sentence citation against authorized retrieved IDs."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="verify_citations")

    if state.get("abstained"):
        await _emit(deps, "STEP_FINISHED", stepName="verify_citations")
        return {}

    raw_answer = state.get("answer") or {}
    parsed = CitationResponse.model_validate(raw_answer)
    task = str((state.get("intent") or {}).get("task", "lookup"))
    verified = verify_citations(
        parsed,
        list(state.get("retrieved") or []),
        deps.auth_ctx,
        task=task,
        max_date_lag_days=deps.settings.timeline_date_lag_days,
        drop_policy=deps.settings.citation_drop_policy,
        question=str(state.get("question", "")),
    )

    flags = dict(state.get("flags") or {})
    flags["dropped_sentences"] = verified.dropped_sentence_count
    flags["dropped_timeline_entries"] = verified.dropped_timeline_entries
    flags["rejected_source_ids"] = verified.rejected_source_ids
    flags["citation_support_ratio"] = verified.citation_support_ratio
    if verified.abstained and verified.abstain_reason_type:
        flags["abstain_reason_type"] = verified.abstain_reason_type

    await _emit(deps, "STEP_FINISHED", stepName="verify_citations")
    return {
        "answer": {
            "sentences": [s.model_dump(mode="json") for s in verified.sentences],
            "timeline_entries": [e.model_dump(mode="json") for e in verified.timeline_entries],
            "citations": verified.citations,
            "rendered_text": verified.rendered_text,
        },
        "abstained": verified.abstained,
        "abstain_reason": verified.abstain_reason,
        "flags": flags,
    }


async def sanitize_output_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Strip unsafe content and stream verified timeline entries progressively via AG-UI."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="sanitize_output")
    answer = dict(state.get("answer") or {})
    flags = dict(state.get("flags") or {})

    citations = list(answer.get("citations") or [])
    allowed_domains = extract_allowed_domains([str(c.get("source_uri", "")) for c in citations])
    cite_num_by_id = {
        str(c.get("chunk_id", "")): int(c.get("index", 0)) for c in citations if c.get("chunk_id")
    }

    rendered = str(answer.get("rendered_text", ""))
    san_rendered = sanitize_output(rendered, allowed_domains=allowed_domains)
    answer["rendered_text"] = san_rendered.text

    canary_seen = san_rendered.canary_redacted
    clean_sentences: list[dict[str, Any]] = []
    for sent in answer.get("sentences") or []:
        s_res = sanitize_output(str(sent.get("text", "")), allowed_domains=allowed_domains)
        canary_seen = canary_seen or s_res.canary_redacted
        clean_sentences.append({"text": s_res.text, "source_ids": list(sent.get("source_ids", []))})
    answer["sentences"] = clean_sentences

    clean_timeline: list[dict[str, Any]] = []
    abstained = bool(state.get("abstained", False))
    for idx, entry in enumerate(answer.get("timeline_entries") or [], start=1):
        t_res = sanitize_output(str(entry.get("text", "")), allowed_domains=allowed_domains)
        canary_seen = canary_seen or t_res.canary_redacted
        s_ids = [str(sid) for sid in (entry.get("source_ids") or [])]
        clean_entry = {
            "date": str(entry.get("date", "")),
            "text": t_res.text,
            "source_ids": s_ids,
        }
        clean_timeline.append(clean_entry)
        if not abstained and clean_entry["date"] and clean_entry["text"] and s_ids:
            await _emit(
                deps,
                "CUSTOM",
                name="timeline_entry",
                value={
                    "index": idx,
                    **clean_entry,
                    "citation_numbers": [cite_num_by_id[s] for s in s_ids if s in cite_num_by_id],
                },
            )
    answer["timeline_entries"] = clean_timeline

    flags["canary_redacted"] = canary_seen
    flags["stripped_images"] = san_rendered.stripped_images
    flags["stripped_html"] = san_rendered.stripped_html
    flags["stripped_urls"] = san_rendered.stripped_urls

    await _emit(deps, "STEP_FINISHED", stepName="sanitize_output")
    return {"answer": answer, "flags": flags}
