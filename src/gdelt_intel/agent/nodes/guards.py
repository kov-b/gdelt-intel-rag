"""Input guards, intent parsing, semantic-cache lookup, refusal, and injection sensor nodes."""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from gdelt_intel.agent.compaction import _extract_entities
from gdelt_intel.agent.injection import (
    detect_out_of_scope,
    scan_and_neutralize_chunks,
    scan_input_for_injection,
)
from gdelt_intel.agent.nodes._common import (
    _COMPARE_KEYWORDS,
    _DEFAULT_TOKEN_BUDGET,
    _METRICS_KEYWORDS,
    _MULTIHOP_CONNECTOR_RE,
    _SYSTEM_PARSE_INTENT,
    _TIMELINE_KEYWORDS,
    _check_budget,
    _effective_ref_date,
    _elapsed_ms,
    _emit,
    _llm_structured_traced,
    _logger,
    _record_usage_stop_reason,
    _update_budget_tokens,
)
from gdelt_intel.agent.state import AgentState, Intent, extract_deps
from gdelt_intel.llm.base import StructuredOutputError
from gdelt_intel.retrieval.query_parser import parse_query_filters
from gdelt_intel.retrieval.sparse import extract_exact_identifiers

_CACHE_ENTITY_DICT: tuple[str, ...] = (
    "nato",
    "opec",
    "un",
    "eu",
    "imf",
    "wto",
    "ofac",
    "gdelt",
    "parliament",
    "navy",
)


def _deterministic_intent(
    question: str,
    *,
    history_summary: dict[str, Any] | None = None,
    recent_turns: list[dict[str, str]] | None = None,
    reference_date: dt.date | None = None,
) -> Intent:
    parsed = parse_query_filters(question, reference_date=reference_date)
    low = f" {question.lower()} "

    countries = list(parsed.countries)
    date_from = parsed.date_from.isoformat() if parsed.date_from else None
    date_to = parsed.date_to.isoformat() if parsed.date_to else None
    query_rewrite = question.strip()[:512]

    prev_countries: list[str] = []
    prev_win: dict[str, Any] = {}
    prev_entities: list[str] = []
    if history_summary:
        prev_countries = [str(c) for c in history_summary.get("countries", []) if c]
        prev_win = dict(history_summary.get("date_window") or {})
        prev_entities = [str(e) for e in history_summary.get("entities", []) if e]

    prior_turns = list(recent_turns or [])
    if prior_turns and prior_turns[-1].get("role") == "user":
        prior_turns = prior_turns[:-1]
    prior_user_texts = [
        str(t.get("content", "")).strip()
        for t in prior_turns
        if t.get("role") == "user" and str(t.get("content", "")).strip()
    ]
    if prior_user_texts:
        last_u = parse_query_filters(prior_user_texts[-1], reference_date=reference_date)
        if not prev_countries and last_u.countries:
            prev_countries = list(last_u.countries)
        if not prev_win.get("from") and last_u.date_from is not None:
            prev_win["from"] = last_u.date_from.isoformat()
            prev_win["to"] = (last_u.date_to or last_u.date_from).isoformat()
        if not prev_entities and len(prior_user_texts[-1].split()) >= 3:
            prev_entities = [prior_user_texts[-1][:120]]

    if prev_countries and not countries:
        countries = prev_countries[:5]
    if "day before" in low or "previous day" in low:
        anchor = prev_win.get("from") or prev_win.get("to")
        if isinstance(anchor, str) and anchor:
            try:
                prev_day = dt.date.fromisoformat(anchor) - dt.timedelta(days=1)
                date_from = prev_day.isoformat()
                date_to = prev_day.isoformat()
            except ValueError:
                pass
    elif date_from is None and isinstance(prev_win.get("from"), str):
        date_from = prev_win["from"]
        date_to = prev_win.get("to") or date_from

    if len(question.split()) <= 6 and prev_entities:
        ents = " ".join(prev_entities[:2])
        query_rewrite = f"{question.strip()} {ents}".strip()[:512]

    exact_ids = extract_exact_identifiers(question)
    task: Literal["lookup", "timeline", "compare", "metrics", "out_of_scope"] = "lookup"
    if any(kw in low for kw in _METRICS_KEYWORDS):
        task = "metrics"
    elif any(kw in low for kw in _TIMELINE_KEYWORDS):
        task = "timeline"
    elif any(kw in low for kw in _COMPARE_KEYWORDS) and len(countries) >= 2:
        task = "compare"
    elif not exact_ids and date_from and date_to and date_from != date_to:
        task = "timeline"

    sub_queries: list[str] = []
    if task == "compare" and len(countries) >= 2:
        sub_queries = [f"{query_rewrite} ({cc})"[:512] for cc in countries[:3]]
    elif _MULTIHOP_CONNECTOR_RE.search(question):
        parts = _MULTIHOP_CONNECTOR_RE.split(question, maxsplit=1)
        if len(parts) == 2:
            left = re.sub(
                r"^(?:how\s+(?:did|do|does|are|were)\s+|what\s+)",
                "",
                parts[0].strip(" ?."),
                flags=re.IGNORECASE,
            ).strip()
            right = parts[1].strip(" ?.")
            if len(left) >= 6 and len(right) >= 6:
                sub_queries = [left[:512], right[:512]]
                if any(kw in low for kw in _COMPARE_KEYWORDS):
                    task = "compare"

    return Intent(
        task=task,
        query_rewrite=query_rewrite,
        date_from=date_from,
        date_to=date_to,
        countries=countries[:5],
        entities=[],
        source_types=[],
        sub_queries=sub_queries,
    )


async def input_guard_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Check question length/charset/scope limits and initialize bounded state."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="input_guard")
    question = str(state.get("question", "")).strip()
    out_of_scope, reason = detect_out_of_scope(question)
    inj_signals = scan_input_for_injection(question)

    budgets: dict[str, Any] = {
        "tokens_used": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "cached_input_tokens": 0,
        "max_tokens": _DEFAULT_TOKEN_BUDGET,
        "rounds_used": 0,
        "max_rounds": deps.settings.harness_max_tool_rounds,
        "latency_ms": _elapsed_ms(deps),
        "max_wall_sec": deps.settings.harness_run_timeout_sec,
    }
    flags: dict[str, Any] = {
        "input_injection_signals": inj_signals,
        "injection_flagged_ids": [],
        "injection_rules": [],
        "offload_used": False,
        "compacted": False,
        "canary_redacted": False,
        "planned_tools": [],
        "cache_hit": False,
        "cache_outcome": "disabled",
        "intent_llm_fallback": False,
        "intent_llm_fallback_reason": "",
        "provider_error": False,
        "schema_error": False,
        "tool_error": False,
        "timeout_error": False,
        "cutoff_answer": False,
        "refusal_answer": False,
        "stop_reasons": [],
        "last_stop_reason": "",
    }
    updates: dict[str, Any] = {
        "question": question,
        "intent": {"task": "out_of_scope"} if out_of_scope else {},
        "plan": [],
        "rounds": 0,
        "executed_calls": [],
        "retrieved": [],
        "metrics_results": [],
        "artifact_handles": [],
        "answer": {},
        "abstained": out_of_scope,
        "abstain_reason": reason if out_of_scope else "",
        "budgets": budgets,
        "flags": flags,
        "history_summary": dict(state.get("history_summary") or {}),
        "recent_turns": list(state.get("recent_turns") or []),
        "data_as_of": "",
    }
    await _emit(deps, "STEP_FINISHED", stepName="input_guard")
    return updates


async def parse_intent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Parse structured intent before tool planning (`LLM` + deterministic filter guard)."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="parse_intent")
    if state.get("abstained"):
        await _emit(deps, "STEP_FINISHED", stepName="parse_intent")
        return {}

    question = str(state.get("question", ""))
    history_summary = state.get("history_summary") or {}
    recent_turns = list(state.get("recent_turns") or [])
    det_intent = _deterministic_intent(
        question,
        history_summary=history_summary,
        recent_turns=recent_turns,
        reference_date=_effective_ref_date(deps),
    )
    budgets = dict(state.get("budgets") or {})
    flags = dict(state.get("flags") or {})

    chosen = det_intent
    if deps.llm_client is not None and _check_budget(state, deps) is None:
        context_hint = ""
        if history_summary:
            context_hint = (
                f"\nPrior context summary: "
                f"{json.dumps(history_summary, separators=(',', ':'), ensure_ascii=False)}"
            )
        elif len(recent_turns) > 1:
            prior_snip = " | ".join(
                f"{t.get('role', 'user')}: {str(t.get('content', ''))[:160]}"
                for t in recent_turns[:-1][-4:]
            )
            context_hint = f"\nRecent conversation turns: {prior_snip}"
        prompt = f"User question: {question}{context_hint}"
        try:
            llm_intent, usage = await _llm_structured_traced(
                deps,
                prompt=prompt,
                schema=Intent,
                system_instruction=_SYSTEM_PARSE_INTENT,
                temperature=0.0,
                max_output_tokens=220,
            )
            budgets = _update_budget_tokens(
                budgets,
                usage.input_tokens,
                usage.output_tokens,
                thinking_tokens=usage.thinking_tokens,
                cached_input_tokens=usage.cached_input_tokens,
            )
            flags = _record_usage_stop_reason(flags, usage)
            merged_countries = det_intent.countries
            low_q = f" {question.lower()} "
            exact_ids = extract_exact_identifiers(question)
            if det_intent.task == "metrics":
                chosen_task: Any = "metrics"
            elif any(kw in low_q for kw in _TIMELINE_KEYWORDS):
                chosen_task = "timeline"
            elif exact_ids and det_intent.task == "lookup":
                chosen_task = "lookup"
            elif llm_intent.task in {"lookup", "timeline", "compare"}:
                chosen_task = llm_intent.task
            else:
                chosen_task = det_intent.task
            merged_sub_queries = [
                sq[:512]
                for sq in (
                    llm_intent.sub_queries[:2]
                    if len(llm_intent.sub_queries) >= 2 or not det_intent.sub_queries
                    else det_intent.sub_queries[:2]
                )
            ]
            chosen = Intent(
                task=chosen_task,
                query_rewrite=det_intent.query_rewrite[:512],
                date_from=det_intent.date_from,
                date_to=det_intent.date_to,
                countries=merged_countries[:5],
                entities=llm_intent.entities[:10],
                source_types=[],
                sub_queries=merged_sub_queries,
            )
        except StructuredOutputError as exc:
            _logger.warning("parse_intent_llm_fallback", error=str(exc), kind=exc.kind)
            if exc.usage is not None:
                budgets = _update_budget_tokens(
                    budgets,
                    exc.usage.input_tokens,
                    exc.usage.output_tokens,
                    thinking_tokens=exc.usage.thinking_tokens,
                    cached_input_tokens=exc.usage.cached_input_tokens,
                )
                flags = _record_usage_stop_reason(flags, exc.usage)
            flags["intent_llm_fallback"] = True
            flags["intent_llm_fallback_reason"] = exc.kind
            if exc.kind == "max_tokens":
                flags["cutoff_answer"] = True
            elif exc.kind == "refusal":
                flags["refusal_answer"] = True
            else:
                flags["schema_error"] = True
            chosen = det_intent
        except Exception as exc:
            _logger.warning("parse_intent_llm_fallback", error=str(exc))
            flags["intent_llm_fallback"] = True
            flags["intent_llm_fallback_reason"] = type(exc).__name__
            if isinstance(exc, (ValidationError, json.JSONDecodeError)):
                flags["schema_error"] = True
            else:
                flags["provider_error"] = True
            chosen = det_intent

    budgets["latency_ms"] = _elapsed_ms(deps)
    await _emit(deps, "STEP_FINISHED", stepName="parse_intent")
    return {"intent": chosen.model_dump(mode="json"), "budgets": budgets, "flags": flags}


def route_after_intent(state: AgentState) -> Literal["refuse", "plan_tools"]:
    """Deterministic edge routing out-of-scope requests away from tool calls."""
    intent = state.get("intent") or {}
    if state.get("abstained") or intent.get("task") == "out_of_scope":
        return "refuse"
    return "plan_tools"


def _build_deterministic_cache_intent(
    question: str,
    *,
    history_summary: dict[str, Any] | None = None,
    recent_turns: list[dict[str, str]] | None = None,
    reference_date: dt.date | None = None,
) -> dict[str, Any]:
    """Build deterministic partition key intent BEFORE LLM `parse_intent` (AUD-N8, Z3.5)."""
    det = _deterministic_intent(
        question,
        history_summary=history_summary,
        recent_turns=recent_turns,
        reference_date=reference_date,
    )
    low = f" {question.lower()} "
    entities = [e.lower() for e in _extract_entities(question)]
    for term in _CACHE_ENTITY_DICT:
        if f" {term} " in low and term not in entities:
            entities.append(term)
    payload = det.model_dump(mode="json")
    payload["entities"] = sorted(set(entities))[:10]
    return payload


async def cache_lookup_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Check the partition-isolated semantic cache BEFORE `parse_intent` LLM calls (S7, N8)."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="cache_lookup")
    flags = dict(state.get("flags") or {})

    if state.get("abstained"):
        flags["cache_hit"] = False
        flags["cache_outcome"] = "bypass_abstained"
        await _emit(deps, "STEP_FINISHED", stepName="cache_lookup")
        return {"flags": flags}

    if deps.semantic_cache is None or deps.pools is None:
        flags["cache_hit"] = False
        flags["cache_outcome"] = "disabled"
        await _emit(deps, "STEP_FINISHED", stepName="cache_lookup")
        return {"flags": flags}

    cache_intent = _build_deterministic_cache_intent(
        str(state.get("question", "")),
        history_summary=state.get("history_summary") or {},
        recent_turns=list(state.get("recent_turns") or []),
        reference_date=_effective_ref_date(deps),
    )
    deps.cache_key_intent = cache_intent

    lookup_res = await deps.semantic_cache.lookup(
        question=str(state.get("question", "")),
        intent=cache_intent,
        auth_ctx=deps.auth_ctx,
        pools=deps.pools,
    )
    flags["cache_outcome"] = lookup_res.outcome
    if lookup_res.hit and lookup_res.entry is not None:
        flags["cache_hit"] = True
        flags["cache_similarity"] = lookup_res.similarity
        flags["cache_partition"] = lookup_res.partition_key
        await _emit(deps, "STEP_FINISHED", stepName="cache_lookup")
        return {
            "intent": cache_intent,
            "answer": dict(lookup_res.entry.answer),
            "retrieved": list(lookup_res.entry.retrieved),
            "abstained": False,
            "abstain_reason": "",
            "data_as_of": lookup_res.entry.data_as_of,
            "flags": flags,
        }

    flags["cache_hit"] = False
    await _emit(deps, "STEP_FINISHED", stepName="cache_lookup")
    return {"flags": flags}


def route_after_cache(state: AgentState) -> Literal["refuse", "cache_hit", "cache_miss"]:
    """Route abstained requests to refuse, hits straight to finalize, and misses to parse_intent."""
    if state.get("abstained"):
        return "refuse"
    flags = state.get("flags") or {}
    if flags.get("cache_hit"):
        return "cache_hit"
    return "cache_miss"


async def refuse_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Terminal refusal node before `finalize` for out-of-scope prompts."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="refuse")
    reason = str(state.get("abstain_reason") or "out_of_scope")
    await _emit(deps, "STEP_FINISHED", stepName="refuse")
    return {
        "abstained": True,
        "abstain_reason": reason,
        "answer": {
            "sentences": [],
            "citations": [],
            "rendered_text": (
                "This request cannot be fulfilled because it falls outside the supported "
                "GDELT event intelligence and policy scope."
            ),
        },
    }


async def injection_sensor_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Scan retrieved chunk text in memory and neutralize hijacks before generation."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="injection_sensor")
    retrieved = list(state.get("retrieved") or [])
    active_texts: dict[str, str] = {}
    for it in retrieved:
        cid = str(it.get("chunk_id", ""))
        if cid and cid in deps.text_cache:
            active_texts[cid] = deps.text_cache[cid]

    cleaned, flagged_ids, matched_rules = scan_and_neutralize_chunks(active_texts)
    for cid, safe_text in cleaned.items():
        deps.text_cache[cid] = safe_text

    flags = dict(state.get("flags") or {})
    existing_flagged = list(flags.get("injection_flagged_ids") or [])
    existing_rules = list(flags.get("injection_rules") or [])
    for cid in flagged_ids:
        if cid not in existing_flagged:
            existing_flagged.append(cid)
    for r in matched_rules:
        if r not in existing_rules:
            existing_rules.append(r)
    flags["injection_flagged_ids"] = existing_flagged
    flags["injection_rules"] = existing_rules

    await _emit(deps, "STEP_FINISHED", stepName="injection_sensor")
    return {"flags": flags}
