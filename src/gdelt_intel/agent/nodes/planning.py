"""Deterministic plan-before-read tool planning and bounded query reformulation nodes."""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from gdelt_intel.agent.nodes._common import (
    _SYSTEM_PARSE_INTENT,
    _check_budget,
    _effective_ref_date,
    _elapsed_ms,
    _emit,
    _llm_structured_traced,
    _logger,
    _record_usage_stop_reason,
    _update_budget_tokens,
)
from gdelt_intel.agent.state import AgentDeps, AgentState, ReformulatedQuery, extract_deps
from gdelt_intel.llm.base import StructuredOutputError
from gdelt_intel.retrieval.sparse import extract_exact_identifiers

_CAMEO_ROOT_CODE_RE = re.compile(r"\broot\s+code\s+(\d{2})\b", re.IGNORECASE)
_ISO_DATE_STRICT_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}\Z")
_COUNTRY_ISO2_RE = re.compile(r"\A[A-Z]{2}\Z")
_ROOT_CODE_STRICT_RE = re.compile(r"\A\d{2}\Z")


def _extract_root_code(question: str) -> str | None:
    match = _CAMEO_ROOT_CODE_RE.search(question)
    return match.group(1) if match is not None else None


def _build_safe_sandbox_metrics_sql(
    *,
    date_from: str,
    date_to: str,
    country: str | None = None,
    root_code: str | None = None,
) -> str | None:
    """Build deterministic read-only DuckDB SQL strictly from validated scalar literals (S5)."""
    if not (_ISO_DATE_STRICT_RE.match(date_from) and _ISO_DATE_STRICT_RE.match(date_to)):
        return None
    clauses = [f"event_date >= DATE '{date_from}'", f"event_date <= DATE '{date_to}'"]
    if country is not None:
        if not _COUNTRY_ISO2_RE.match(country):
            return None
        clauses.append(f"TRIM(action_country_iso2) = '{country}'")
    if root_code is not None:
        if not _ROOT_CODE_STRICT_RE.match(root_code):
            return None
        clauses.append(f"root_code = '{root_code}'")
    where_sql = " AND ".join(clauses)
    return (
        "SELECT COUNT(*) AS event_count, "  # noqa: S608 - literals strictly validated above
        "COALESCE(SUM(num_mentions), 0) AS total_mentions, "
        "COALESCE(SUM(num_articles), 0) AS total_articles "
        f"FROM events WHERE {where_sql}"
    )


def _clamp_date_window(
    date_from: str | None,
    date_to: str | None,
    *,
    max_days: int,
) -> tuple[str | None, str | None]:
    if not date_from and not date_to:
        return None, None
    try:
        df = dt.date.fromisoformat(date_from) if date_from else dt.date.fromisoformat(str(date_to))
        dt_end = dt.date.fromisoformat(date_to) if date_to else df
    except ValueError:
        return None, None
    if dt_end < df:
        df, dt_end = dt_end, df
    if (dt_end - df).days > max_days:
        df = dt_end - dt.timedelta(days=max_days)
    return df.isoformat(), dt_end.isoformat()


def _sample_timeline_days(buckets: list[str], *, max_days: int = 3) -> list[str]:
    """Deterministically sample up to `max_days` active dates evenly across a sorted window."""
    unique_days = sorted({d.strip()[:10] for d in buckets if len(d.strip()) >= 10})
    if len(unique_days) <= max_days:
        return unique_days
    if max_days <= 1:
        return [unique_days[0]]
    indices = sorted({round(i * (len(unique_days) - 1) / (max_days - 1)) for i in range(max_days)})
    return [unique_days[idx] for idx in indices]


def _build_timeline_bucket_specs(
    state: AgentState,
    deps: AgentDeps,
    *,
    metric_payloads: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    intent = state.get("intent") or {}
    question = str(state.get("question", "")).strip()
    query_text = str(intent.get("query_rewrite") or question)[:512] or question[:512]
    countries = [
        str(c).strip().upper()
        for c in (intent.get("countries") or [])
        if isinstance(c, str) and len(c.strip()) == 2
    ][:5]
    source_types = [
        str(st) for st in (intent.get("source_types") or []) if st in {"gdelt_event", "tenant_doc"}
    ][:2]
    root_code = _extract_root_code(question)

    active_days: list[str] = []
    for m_payload in metric_payloads:
        for bucket in m_payload.get("buckets", []):
            if int(bucket.get("event_count", 0)) > 0 and bucket.get("bucket"):
                active_days.append(str(bucket["bucket"]))

    if root_code is not None:
        df, dt_end = _clamp_date_window(
            intent.get("date_from") or (min(active_days) if active_days else None),
            intent.get("date_to") or (max(active_days) if active_days else None),
            max_days=deps.settings.mcp_max_window_days,
        )
        rc_args: dict[str, Any] = {
            "query": query_text,
            "root_code": root_code,
            "source_types": ["gdelt_event"],
            "top_k": min(deps.settings.mcp_max_top_k, 20),
        }
        if df and dt_end:
            rc_args["date_from"] = df
            rc_args["date_to"] = dt_end
        if countries:
            rc_args["countries"] = countries
        return [{"name": "hybrid_search", "arguments": rc_args}]

    sampled_days = _sample_timeline_days(active_days, max_days=3)
    specs: list[dict[str, Any]] = []
    if sampled_days:
        for day in sampled_days:
            s_args: dict[str, Any] = {
                "query": query_text,
                "date_from": day,
                "date_to": day,
                "top_k": 8,
            }
            if countries:
                s_args["countries"] = countries
            if source_types:
                s_args["source_types"] = source_types
            specs.append({"name": "hybrid_search", "arguments": s_args})
    else:
        df, dt_end = _clamp_date_window(
            intent.get("date_from"),
            intent.get("date_to"),
            max_days=deps.settings.mcp_max_window_days,
        )
        s_args = {"query": query_text, "top_k": 8}
        if df and dt_end:
            s_args["date_from"] = df
            s_args["date_to"] = dt_end
        if countries:
            s_args["countries"] = countries
        if source_types:
            s_args["source_types"] = source_types
        specs.append({"name": "hybrid_search", "arguments": s_args})
    return specs


async def plan_tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Deterministically plan all MCP tool calls BEFORE any retrieved text is read (S5)."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="plan_tools")
    intent = state.get("intent") or {}
    question = str(state.get("question", "")).strip()
    task = str(intent.get("task", "lookup"))
    query_text = str(intent.get("query_rewrite") or question)[:512]
    df, dt_end = _clamp_date_window(
        intent.get("date_from"),
        intent.get("date_to"),
        max_days=deps.settings.mcp_max_window_days,
    )
    countries = [
        str(c).strip().upper()
        for c in (intent.get("countries") or [])
        if isinstance(c, str) and len(c.strip()) == 2
    ][:5]
    source_types = [
        str(st) for st in (intent.get("source_types") or []) if st in {"gdelt_event", "tenant_doc"}
    ][:2]

    plan: list[dict[str, Any]] = []
    exact_ids = extract_exact_identifiers(question)
    root_code = _extract_root_code(question)
    if task == "metrics":
        anchor = _effective_ref_date(deps)
        lookback = min(6, deps.settings.mcp_max_window_days)
        m_df = df or (anchor - dt.timedelta(days=lookback)).isoformat()
        m_dt = dt_end or anchor.isoformat()
        args: dict[str, Any] = {
            "date_from": m_df,
            "date_to": m_dt,
            "group_by": "root_code" if root_code else ("country" if not countries else "day"),
            "limit": 20,
        }
        if countries:
            args["country"] = countries[0]
        if root_code:
            args["root_code"] = root_code
        plan.append({"name": "query_event_metrics", "arguments": args})
        if "run_sandbox" in deps.settings.allowed_mcp_tools:
            sandbox_sql = _build_safe_sandbox_metrics_sql(
                date_from=m_df,
                date_to=m_dt,
                country=countries[0] if countries else None,
                root_code=root_code,
            )
            if sandbox_sql is not None:
                plan.append(
                    {
                        "name": "run_sandbox",
                        "arguments": {"language": "sql", "code": sandbox_sql},
                    }
                )
    elif task == "timeline":
        anchor = _effective_ref_date(deps)
        lookback = min(14, deps.settings.mcp_max_window_days)
        t_df = df or (anchor - dt.timedelta(days=lookback)).isoformat()
        t_dt = dt_end or anchor.isoformat()
        t_args: dict[str, Any] = {
            "date_from": t_df,
            "date_to": t_dt,
            "group_by": "day",
            "limit": 31,
        }
        if len(countries) == 1:
            t_args["country"] = countries[0]
        if root_code:
            t_args["root_code"] = root_code
        plan.append({"name": "query_event_metrics", "arguments": t_args})
    elif len(exact_ids) >= 2:
        for idx, ident in enumerate(exact_ids[:3]):
            is_cluster = ident.startswith("cls_")
            id_args: dict[str, Any] = {
                "query": f"{ident} {query_text}"[:512] if is_cluster else ident,
                "top_k": 8,
                "source_types": ["gdelt_event"] if is_cluster else ["tenant_doc"],
            }
            if is_cluster and countries:
                id_args["countries"] = countries
            plan.append(
                {
                    "name": "hybrid_search",
                    "arguments": id_args,
                    "hop_id": f"hop_{idx + 1}",
                    "sub_query": ident,
                }
            )
    elif (
        task == "compare"
        or len([sq for sq in (intent.get("sub_queries") or []) if str(sq).strip()]) >= 2
    ):
        sub_queries = [str(sq)[:512] for sq in (intent.get("sub_queries") or []) if str(sq).strip()]
        if not sub_queries and len(countries) >= 2:
            sub_queries = [f"{query_text} {cc}"[:512] for cc in countries[:2]]
        if sub_queries:
            for idx, sq in enumerate(sub_queries[:2]):
                s_args: dict[str, Any] = {"query": sq, "top_k": 10}
                if df and dt_end:
                    s_args["date_from"] = df
                    s_args["date_to"] = dt_end
                if len(countries) >= 2 and idx < len(countries):
                    s_args["countries"] = [countries[idx]]
                elif countries:
                    s_args["countries"] = countries
                plan.append(
                    {
                        "name": "hybrid_search",
                        "arguments": s_args,
                        "hop_id": f"hop_{idx + 1}",
                        "sub_query": sq,
                    }
                )

    if not plan:
        h_args: dict[str, Any] = {
            "query": query_text or question[:512],
            "top_k": min(deps.settings.mcp_max_top_k, 20),
        }
        if not exact_ids and df and dt_end:
            h_args["date_from"] = df
            h_args["date_to"] = dt_end
        if not exact_ids and countries:
            h_args["countries"] = countries
        if source_types:
            h_args["source_types"] = source_types
        plan.append({"name": "hybrid_search", "arguments": h_args})

    flags = dict(state.get("flags") or {})
    flags["planned_tools"] = [p["name"] for p in plan]
    await _emit(deps, "STEP_FINISHED", stepName="plan_tools")
    return {"plan": plan, "flags": flags}


async def reformulate_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Rewrite search query/date bounds within limits WITHOUT adding new tools or identity."""
    deps = extract_deps(config)
    await _emit(deps, "STEP_STARTED", stepName="reformulate")
    question = str(state.get("question", ""))
    old_plan = list(state.get("plan") or [])
    budgets = dict(state.get("budgets") or {})
    flags = dict(state.get("flags") or {})
    round_num = int(state.get("rounds", 0))

    new_query = f"{question[:460]} news update {round_num + 1}".strip()[:512]
    new_df: str | None = None
    new_dt: str | None = None

    if deps.llm_client is not None and _check_budget(state, deps) is None:
        prompt = (
            f"Original question: {question}\n"
            f"Previous query attempts returned weak results (round {round_num}). "
            "Produce a tighter factual search query and optional bounded date_from/date_to."
        )
        try:
            reform, usage = await _llm_structured_traced(
                deps,
                prompt=prompt,
                schema=ReformulatedQuery,
                system_instruction=_SYSTEM_PARSE_INTENT,
                temperature=0.0,
                max_output_tokens=150,
            )
            budgets = _update_budget_tokens(
                budgets,
                usage.input_tokens,
                usage.output_tokens,
                thinking_tokens=usage.thinking_tokens,
                cached_input_tokens=usage.cached_input_tokens,
            )
            flags = _record_usage_stop_reason(flags, usage)
            if reform.query.strip():
                new_query = reform.query.strip()[:512]
            new_df, new_dt = _clamp_date_window(
                reform.date_from,
                reform.date_to,
                max_days=deps.settings.mcp_max_window_days,
            )
        except StructuredOutputError as exc:
            _logger.warning("reformulate_llm_fallback", error=str(exc), kind=exc.kind)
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
            elif exc.kind == "refusal":
                flags["refusal_answer"] = True
            else:
                flags["schema_error"] = True
        except Exception as exc:
            _logger.warning("reformulate_llm_fallback", error=str(exc))
            if isinstance(exc, (ValidationError, json.JSONDecodeError)):
                flags["schema_error"] = True
            else:
                flags["provider_error"] = True

    updated_plan: list[dict[str, Any]] = []
    for spec in old_plan:
        name = str(spec["name"])
        args = dict(spec.get("arguments") or {})
        if name == "hybrid_search":
            args["query"] = new_query
            if new_df and new_dt:
                args["date_from"] = new_df
                args["date_to"] = new_dt
        updated_plan.append({"name": name, "arguments": args})

    budgets["latency_ms"] = _elapsed_ms(deps)
    await _emit(deps, "STEP_FINISHED", stepName="reformulate")
    return {"plan": updated_plan, "abstain_reason": "", "budgets": budgets, "flags": flags}
