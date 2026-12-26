"""Stateless read-only MCP tool schemas, SQL/hybrid executors, and canonical manifest."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import psycopg
from pydantic import BaseModel, ConfigDict, Field, field_validator

from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.config import default_mcp_protocol_version
from gdelt_intel.db.rls import tenant_tx
from gdelt_intel.ingestion.embedder import EmbedderProtocol
from gdelt_intel.observability.telemetry import get_tracer
from gdelt_intel.pipelines.hybrid_rag import RerankerProtocol
from gdelt_intel.retrieval.hybrid import hybrid_retrieve
from gdelt_intel.retrieval.query_parser import QueryFilters

MCP_PROTOCOL_VERSION = default_mcp_protocol_version()
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_SNIPPET_MAX_CHARS = 400


class HybridSearchInput(BaseModel):
    """Input schema for `hybrid_search` (zero identity fields allowed; extra forbidden)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=512, description="Natural-language search query.")
    date_from: dt.date | None = Field(
        default=None, description="Inclusive start date (YYYY-MM-DD)."
    )
    date_to: dt.date | None = Field(default=None, description="Inclusive end date (YYYY-MM-DD).")
    countries: list[str] | None = Field(
        default=None,
        max_length=5,
        description="Optional ISO-3166-1 alpha-2 country codes (at most 5).",
    )
    source_types: list[Literal["gdelt_event", "tenant_doc"]] | None = Field(
        default=None,
        max_length=2,
        description="Optional corpus source type filter.",
    )
    root_code: str | None = Field(
        default=None,
        pattern=r"^[0-9]{2}$",
        description="Optional 2-digit CAMEO root event code filter.",
    )
    top_k: int = Field(default=10, ge=1, le=20, description="Maximum items to return.")

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped

    @field_validator("countries")
    @classmethod
    def _validate_countries(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for code in value:
            norm = code.strip().upper()
            if len(norm) != 2 or not norm.isalpha():
                raise ValueError(f"Invalid ISO2 country code: {code!r}")
            cleaned.append(norm)
        return cleaned


class HybridSearchItem(BaseModel):
    """Single authorized snippet item returned by `hybrid_search`."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    doc_id: str
    tenant_id: str
    access_role: str
    source_uri: str = ""
    title: str
    event_date: str | None = None
    country: str | None = None
    source_type: str
    score: float
    rerank_score: float | None = None
    snippet: str = Field(max_length=_SNIPPET_MAX_CHARS)


class HybridSearchOutput(BaseModel):
    """Structured output returned by `hybrid_search`."""

    model_config = ConfigDict(extra="forbid")

    items: list[HybridSearchItem]
    returned_count: int
    total_matched: int | None = None


class QueryEventMetricsInput(BaseModel):
    """Input schema for `query_event_metrics` (zero identity fields allowed; extra forbidden)."""

    model_config = ConfigDict(extra="forbid")

    date_from: dt.date = Field(description="Inclusive event start date (YYYY-MM-DD).")
    date_to: dt.date = Field(description="Inclusive event end date (YYYY-MM-DD).")
    country: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z]{2}$",
        description="Optional ISO-3166-1 alpha-2 action country code.",
    )
    actor: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Optional actor name prefix/substring match.",
    )
    root_code: str | None = Field(
        default=None,
        pattern=r"^[0-9]{2}$",
        description="Optional 2-digit CAMEO root event code.",
    )
    group_by: Literal["day", "root_code", "country"] = Field(
        default="day",
        description="Aggregation dimension.",
    )
    limit: int = Field(default=20, ge=1, le=50, description="Maximum grouped buckets.")

    @field_validator("country")
    @classmethod
    def _upper_country(cls, value: str | None) -> str | None:
        return value.strip().upper() if value is not None else None

    @field_validator("actor")
    @classmethod
    def _strip_actor(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class EventMetricBucket(BaseModel):
    """Single aggregated GDELT event metric bucket."""

    model_config = ConfigDict(extra="forbid")

    bucket: str
    event_count: int
    total_articles: int
    total_mentions: int = 0
    mean_goldstein: float | None = None
    mean_tone: float | None = None


class QueryEventMetricsOutput(BaseModel):
    """Structured output returned by `query_event_metrics`."""

    model_config = ConfigDict(extra="forbid")

    group_by: Literal["day", "root_code", "country"]
    buckets: list[EventMetricBucket]
    total_events: int
    total_mentions: int = 0
    filters: dict[str, Any] = Field(default_factory=dict)


class RunSandboxInput(BaseModel):
    """Input schema for opt-in `run_sandbox` over public GDELT events Parquet (<= 4 KB)."""

    model_config = ConfigDict(extra="forbid")

    language: Literal["sql", "python"]
    code: str = Field(
        min_length=1,
        max_length=4096,
        description="Read-only SQL or Python script over the public `events` table.",
    )

    @field_validator("code")
    @classmethod
    def _validate_code_bytes(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("code must not be blank")
        if len(v.encode("utf-8")) > 4096:
            raise ValueError("code must be <= 4096 UTF-8 bytes")
        return v


class RunSandboxOutput(BaseModel):
    """Bounded output schema for `run_sandbox`."""

    model_config = ConfigDict(extra="forbid")

    language: Literal["sql", "python"]
    ok: bool
    rows: list[dict[str, Any]]
    stdout: str
    error: str | None = None
    truncated: bool = False
    duration_ms: int


class SandboxRunnerProtocol(Protocol):
    """Protocol satisfied by `gdelt_env.sandbox_tool.SandboxRunner`."""

    def run(self, *, language: Literal["sql", "python"], code: str) -> Any: ...


# Static parameterized SQL templates keyed by Literal group_by (zero SQL string formatting).
_METRICS_SQL_BY_GROUP: dict[str, str] = {
    "day": """
        SELECT
            event_date::text AS bucket,
            COUNT(*)::int AS event_count,
            COALESCE(SUM(num_articles), 0)::int AS total_articles,
            COALESCE(SUM(num_mentions), 0)::int AS total_mentions,
            AVG(goldstein)::double precision AS mean_goldstein,
            AVG(avg_tone)::double precision AS mean_tone
        FROM events
        WHERE event_date >= %s::date
          AND event_date <= %s::date
          AND (%s::text IS NULL OR TRIM(action_country_iso2) = %s::text)
          AND (%s::text IS NULL OR actor1_name ILIKE %s OR actor2_name ILIKE %s)
          AND (%s::text IS NULL OR root_code = %s::text)
        GROUP BY event_date
        ORDER BY event_date ASC
        LIMIT %s
    """,
    "root_code": """
        SELECT
            root_code AS bucket,
            COUNT(*)::int AS event_count,
            COALESCE(SUM(num_articles), 0)::int AS total_articles,
            COALESCE(SUM(num_mentions), 0)::int AS total_mentions,
            AVG(goldstein)::double precision AS mean_goldstein,
            AVG(avg_tone)::double precision AS mean_tone
        FROM events
        WHERE event_date >= %s::date
          AND event_date <= %s::date
          AND (%s::text IS NULL OR TRIM(action_country_iso2) = %s::text)
          AND (%s::text IS NULL OR actor1_name ILIKE %s OR actor2_name ILIKE %s)
          AND (%s::text IS NULL OR root_code = %s::text)
        GROUP BY root_code
        ORDER BY event_count DESC, root_code ASC
        LIMIT %s
    """,
    "country": """
        SELECT
            COALESCE(NULLIF(TRIM(action_country_iso2), ''), 'XX') AS bucket,
            COUNT(*)::int AS event_count,
            COALESCE(SUM(num_articles), 0)::int AS total_articles,
            COALESCE(SUM(num_mentions), 0)::int AS total_mentions,
            AVG(goldstein)::double precision AS mean_goldstein,
            AVG(avg_tone)::double precision AS mean_tone
        FROM events
        WHERE event_date >= %s::date
          AND event_date <= %s::date
          AND (%s::text IS NULL OR TRIM(action_country_iso2) = %s::text)
          AND (%s::text IS NULL OR actor1_name ILIKE %s OR actor2_name ILIKE %s)
          AND (%s::text IS NULL OR root_code = %s::text)
        GROUP BY COALESCE(NULLIF(TRIM(action_country_iso2), ''), 'XX')
        ORDER BY event_count DESC, bucket ASC
        LIMIT %s
    """,
}


async def execute_hybrid_search(
    conn: psycopg.AsyncConnection[Any],
    *,
    params: HybridSearchInput,
    auth_ctx: RequestAuthContext,
    embedder: EmbedderProtocol,
    reranker: RerankerProtocol | None = None,
    embed_column: str = "embedding",
) -> dict[str, Any]:
    """Run ADR-004 ACL-predicated hybrid search with bounded snippet output."""
    explicit_filters = (
        QueryFilters(
            date_from=params.date_from,
            date_to=params.date_to,
            countries=params.countries or [],
            root_code=params.root_code,
        )
        if (
            params.date_from is not None
            or params.date_to is not None
            or params.countries
            or params.root_code is not None
        )
        else None
    )
    tracer = get_tracer("gdelt_intel.retrieval")
    with tracer.start_as_current_span("retrieval pgvector_chunks") as span:
        span.set_attribute("gen_ai.operation.name", "retrieval")
        span.set_attribute("gen_ai.data_source.id", "pgvector_chunks")
        # Z2.3 / AUD-N11: Single rerank locus lives in the agent (`rerank_and_compact_node`).
        # MCP returns RRF-fused candidates sorted by relevance without cross-encoder reranking.
        del reranker
        candidate_k = max(params.top_k, 20)
        fused, stage_timings = await hybrid_retrieve(
            conn,
            query=params.query,
            embedder=embedder,
            auth_ctx=auth_ctx,
            top_k=candidate_k,
            candidate_k=max(candidate_k, 20),
            rrf_k=60,
            filters=explicit_filters,
            use_query_parser=explicit_filters is None,
            query_prefix=_BGE_QUERY_PREFIX,
            source_types=params.source_types,
            ef_search=160,
            iterative_scan="relaxed_order",
            embed_column=embed_column,
        )

        ordered = fused
        raw_total_matched = stage_timings.get("chrono_total_matched")
        total_matched = int(raw_total_matched) if raw_total_matched is not None else None
        span.set_attribute("gdelt.returned_count", min(len(ordered), params.top_k))

    items: list[HybridSearchItem] = []
    for chunk in ordered[: params.top_k]:
        score = chunk.rrf_score if chunk.rrf_score is not None else chunk.cosine_similarity
        items.append(
            HybridSearchItem(
                source_id=str(chunk.chunk_id),
                doc_id=str(chunk.doc_id),
                tenant_id=chunk.tenant_id,
                access_role=chunk.access_role,
                source_uri=chunk.source_uri or "",
                title=chunk.title[:200],
                event_date=chunk.event_date.isoformat() if chunk.event_date else None,
                country=chunk.country_iso2.strip() if chunk.country_iso2 else None,
                source_type=chunk.source_type,
                score=round(float(score), 6),
                rerank_score=(
                    round(float(chunk.rerank_score), 6) if chunk.rerank_score is not None else None
                ),
                snippet=chunk.text[:_SNIPPET_MAX_CHARS],
            )
        )
    out = HybridSearchOutput(items=items, returned_count=len(items), total_matched=total_matched)
    return out.model_dump(mode="json")


async def execute_query_event_metrics(
    conn: psycopg.AsyncConnection[Any],
    *,
    params: QueryEventMetricsInput,
    auth_ctx: RequestAuthContext,
) -> dict[str, Any]:
    """Run parameterized aggregate query over public GDELT `events` inside `tenant_tx`."""
    sql = _METRICS_SQL_BY_GROUP[params.group_by]
    actor_like = f"%{params.actor}%" if params.actor is not None else None
    sql_params: tuple[Any, ...] = (
        params.date_from,
        params.date_to,
        params.country,
        params.country,
        actor_like,
        actor_like,
        actor_like,
        params.root_code,
        params.root_code,
        params.limit,
    )
    tracer = get_tracer("gdelt_intel.retrieval")
    with tracer.start_as_current_span("retrieval postgres_events") as span:
        span.set_attribute("gen_ai.operation.name", "retrieval")
        span.set_attribute("gen_ai.data_source.id", "postgres_events")
        async with tenant_tx(conn, auth_ctx):
            async with conn.cursor() as cur:
                await cur.execute("SET LOCAL statement_timeout = 15000")
                await cur.execute(sql, sql_params)
                rows = await cur.fetchall()
        span.set_attribute("gdelt.returned_count", len(rows))

    buckets = [
        EventMetricBucket(
            bucket=str(r[0]),
            event_count=int(r[1]),
            total_articles=int(r[2]),
            total_mentions=int(r[3]),
            mean_goldstein=round(float(r[4]), 4) if r[4] is not None else None,
            mean_tone=round(float(r[5]), 4) if r[5] is not None else None,
        )
        for r in rows
    ]
    echoed_filters: dict[str, Any] = {
        "date_from": params.date_from.isoformat(),
        "date_to": params.date_to.isoformat(),
        "country": params.country,
        "root_code": params.root_code,
    }
    out = QueryEventMetricsOutput(
        group_by=params.group_by,
        buckets=buckets,
        total_events=sum(b.event_count for b in buckets),
        total_mentions=sum(b.total_mentions for b in buckets),
        filters=echoed_filters,
    )
    return out.model_dump(mode="json")


async def execute_run_sandbox(
    *,
    params: RunSandboxInput,
    sandbox_runner: SandboxRunnerProtocol | None = None,
    parquet_path: Path | None = None,
) -> dict[str, Any]:
    """Execute bounded SQL/Python in an isolated sandbox over public GDELT `events`."""
    runner = sandbox_runner
    if runner is None:
        from gdelt_env.sandbox_tool import DEFAULT_PARQUET_PATH, SandboxRunner

        runner = SandboxRunner(parquet_path=parquet_path or DEFAULT_PARQUET_PATH)

    tracer = get_tracer("gdelt_intel.retrieval")
    with tracer.start_as_current_span("tool run_sandbox") as span:
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gdelt.sandbox.language", params.language)
        res = await asyncio.to_thread(runner.run, language=params.language, code=params.code)
        span.set_attribute("gdelt.sandbox.ok", bool(res.ok))

    out = RunSandboxOutput(
        language=params.language,
        ok=bool(res.ok),
        rows=list(res.rows)[:100],
        stdout=str(res.stdout),
        error=str(res.error) if res.error is not None else None,
        truncated=bool(res.truncated),
        duration_ms=int(res.duration_ms),
    )
    return out.model_dump(mode="json")


def _tool_definitions(allowed_tools: Sequence[str] | None = None) -> list[dict[str, Any]]:
    base_specs: list[dict[str, Any]] = [
        {
            "name": "hybrid_search",
            "description": (
                "Search authorized GDELT event cards and intelligence documents using "
                "ACL-filtered dense + FTS hybrid retrieval with optional date/country filters."
            ),
            "inputSchema": HybridSearchInput.model_json_schema(),
            "outputSchema": HybridSearchOutput.model_json_schema(),
        },
        {
            "name": "query_event_metrics",
            "description": (
                "Compute parameterized aggregate counts, article volume, Goldstein scale, and tone "
                "metrics over public GDELT events grouped by day, root_code, or country."
            ),
            "inputSchema": QueryEventMetricsInput.model_json_schema(),
            "outputSchema": QueryEventMetricsOutput.model_json_schema(),
        },
    ]
    if allowed_tools is None:
        return base_specs
    all_specs = [
        *base_specs,
        {
            "name": "run_sandbox",
            "description": (
                "Run bounded read-only SQL (DuckDB) or Python analytics over a read-only "
                "public GDELT events Parquet export in an isolated network-disabled sandbox."
            ),
            "inputSchema": RunSandboxInput.model_json_schema(),
            "outputSchema": RunSandboxOutput.model_json_schema(),
        },
    ]
    allowed_set = set(allowed_tools)
    return [t for t in all_specs if t["name"] in allowed_set]


def build_tool_manifest(allowed_tools: Sequence[str] | None = None) -> dict[str, Any]:
    """Construct canonical tool manifest with per-tool and overall SHA-256 digests."""
    tools = _tool_definitions(allowed_tools)
    tool_hashes: dict[str, str] = {}
    for spec in tools:
        canonical = json.dumps(
            spec, separators=(",", ":"), sort_keys=True, ensure_ascii=False
        ).encode("utf-8")
        tool_hashes[str(spec["name"])] = hashlib.sha256(canonical).hexdigest()

    overall_canonical = json.dumps(
        {"protocol_version": MCP_PROTOCOL_VERSION, "tools": tools},
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(overall_canonical).hexdigest()
    return {
        "schema_version": "1.0",
        "protocol_version": MCP_PROTOCOL_VERSION,
        "tools": tools,
        "tool_hashes": tool_hashes,
        "manifest_sha256": manifest_sha256,
    }


def load_tools_lock(lock_path: Any) -> dict[str, Any]:
    """Load pinned tool manifest lockfile from disk."""
    raw = lock_path.read_text(encoding="utf-8")
    return dict(json.loads(raw))
