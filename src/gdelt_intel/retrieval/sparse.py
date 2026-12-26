"""ACL-predicated lexical PostgreSQL FTS retriever (`ts_rank_cd`, NOT BM25) (§P3.1)."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Sequence
from typing import Any

import psycopg

from gdelt_intel.auth.context import RequestAuthContext, allowed_roles
from gdelt_intel.db.rls import tenant_tx
from gdelt_intel.retrieval.dense import RetrievedChunk
from gdelt_intel.retrieval.query_parser import QueryFilters

_ALLOWED_TSV_COLUMNS = frozenset({"tsv", "tsv_ctx"})

_FTS_STOPWORDS = frozenset(
    {
        "about",
        "across",
        "after",
        "against",
        "among",
        "around",
        "between",
        "compare",
        "could",
        "during",
        "event",
        "events",
        "following",
        "from",
        "how",
        "into",
        "involved",
        "recorded",
        "regarding",
        "related",
        "reported",
        "specific",
        "that",
        "their",
        "these",
        "those",
        "through",
        "under",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "within",
        "would",
    }
)


_EXACT_CLUSTER_ID_RE = re.compile(r"\bcls_[0-9a-f]{8,24}\b", re.IGNORECASE)
_EXACT_MEMO_ID_RE = re.compile(r"\b(?:ACM|BTB|DOC|POL|MEMO|ADV)-\d{3,6}\b", re.IGNORECASE)


def extract_exact_identifiers(query: str) -> list[str]:
    """Extract high-specificity GDELT cluster IDs and policy/memo codes from a query."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _EXACT_CLUSTER_ID_RE.findall(query):
        norm = match.lower()
        if norm not in seen:
            seen.add(norm)
            found.append(norm)
    for match in _EXACT_MEMO_ID_RE.findall(query):
        norm = match.upper()
        if norm not in seen:
            seen.add(norm)
            found.append(norm)
    return found[:6]


def _salient_or_websearch(query: str) -> str:
    """Build an `OR`-joined websearch string prioritizing exact IDs and alphanumeric codes."""
    id_tokens: list[str] = []
    word_tokens: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9_-]{2,}", query):
        cleaned = tok.strip("_-")
        if len(cleaned) < 2:
            continue
        low = cleaned.lower()
        if low in _FTS_STOPWORDS or low in seen:
            continue
        seen.add(low)
        if any(ch.isdigit() for ch in cleaned) or "_" in cleaned or "-" in cleaned:
            id_tokens.append(low)
        else:
            word_tokens.append(low)
    prioritized = (id_tokens + word_tokens)[:12]
    return " OR ".join(prioritized)


_EXACT_ID_SQL = """
    WITH matched AS (
        SELECT
            c.chunk_id,
            c.doc_id,
            c.tenant_id,
            c.access_role,
            c.source_type,
            c.title,
            c.chunk_index,
            c.text,
            c.token_count,
            c.event_date,
            c.country_iso2,
            (
                SELECT COUNT(*)::int
                FROM unnest(%s::text[]) AS needle
                WHERE strpos(lower(c.text), needle) > 0
            ) AS body_match_count,
            (
                SELECT COUNT(*)::int
                FROM unnest(%s::text[]) AS needle
                WHERE strpos(lower(c.text), needle) > 0
                   OR strpos(lower(c.title), needle) > 0
            ) AS match_count
        FROM chunks c
        WHERE c.deleted_at IS NULL
          AND (
              (c.tenant_id = 'global_public' AND c.access_role = 'public')
              OR (c.tenant_id = %s AND c.access_role = ANY(%s))
          )
          AND (%s::text[] IS NULL OR c.source_type = ANY(%s::text[]))
          AND c.tsv @@ websearch_to_tsquery('english', %s)
          AND EXISTS (
              SELECT 1
              FROM unnest(%s::text[]) AS needle
              WHERE strpos(lower(c.text), needle) > 0
                 OR strpos(lower(c.title), needle) > 0
          )
        ORDER BY body_match_count DESC, match_count DESC, c.chunk_id ASC
        LIMIT %s
    )
    SELECT
        m.chunk_id,
        m.doc_id,
        m.tenant_id,
        m.access_role,
        m.source_type,
        d.source_uri,
        m.title,
        m.chunk_index,
        m.text,
        m.token_count,
        m.event_date,
        m.country_iso2,
        (m.body_match_count + m.match_count)::double precision,
        d.untrusted_text,
        d.is_adversarial
    FROM matched m
    JOIN documents d ON d.doc_id = m.doc_id AND d.deleted_at IS NULL
    ORDER BY m.body_match_count DESC, m.match_count DESC, m.chunk_id ASC
"""


async def exact_id_retrieve(
    conn: psycopg.AsyncConnection[Any],
    *,
    identifiers: Sequence[str],
    auth_ctx: RequestAuthContext,
    top_k: int = 10,
    source_types: Sequence[str] | None = None,
) -> list[RetrievedChunk]:
    """Retrieve chunks matching exact IDs (cluster/memo codes) under `tenant_tx` ACLs.

    Intentionally omits date/country filters so undated policy memos (`event_date IS NULL`)
    remain discoverable during multi-hop queries that also cite event dates.
    """
    if top_k <= 0:
        raise ValueError("top_k must be >= 1")
    needles = [ident.strip().lower() for ident in identifiers if ident.strip()]
    if not needles:
        return []
    roles = list(allowed_roles(auth_ctx.role))
    src_types = list(source_types) if source_types else None
    tsquery_or = " OR ".join(f'"{n}"' for n in needles)
    params: tuple[Any, ...] = (
        needles,
        needles,
        auth_ctx.tenant_id,
        roles,
        src_types,
        src_types,
        tsquery_or,
        needles,
        top_k,
    )
    async with tenant_tx(conn, auth_ctx):
        async with conn.cursor() as cur:
            await cur.execute(_EXACT_ID_SQL, params)
            rows = await cur.fetchall()

    out: list[RetrievedChunk] = []
    for row in rows:
        match_score = float(row[12]) if row[12] is not None else 1.0
        out.append(
            RetrievedChunk(
                chunk_id=row[0],
                doc_id=row[1],
                tenant_id=str(row[2]),
                access_role=str(row[3]),
                source_type=str(row[4]),
                source_uri=str(row[5] or ""),
                title=str(row[6] or ""),
                chunk_index=int(row[7]),
                text=str(row[8]),
                token_count=int(row[9]),
                event_date=row[10],
                country_iso2=str(row[11]) if row[11] is not None else None,
                cosine_similarity=0.0,
                fts_score=round(match_score, 6),
                untrusted_text=bool(row[13]),
                is_adversarial=bool(row[14]),
            )
        )
    return out


_CHRONO_EVENT_SQL = """
    SELECT
        c.chunk_id,
        c.doc_id,
        c.tenant_id,
        c.access_role,
        c.source_type,
        d.source_uri,
        c.title,
        c.chunk_index,
        c.text,
        c.token_count,
        c.event_date,
        c.country_iso2,
        d.untrusted_text,
        d.is_adversarial,
        COUNT(*) OVER()::int AS total_matched
    FROM chunks c
    JOIN documents d ON d.doc_id = c.doc_id AND d.deleted_at IS NULL
    WHERE c.deleted_at IS NULL
      AND c.source_type = 'gdelt_event'
      AND (
          (c.tenant_id = 'global_public' AND c.access_role = 'public')
          OR (c.tenant_id = %s AND c.access_role = ANY(%s))
      )
      AND (%s::date IS NULL OR c.event_date >= %s::date)
      AND (%s::date IS NULL OR c.event_date <= %s::date)
      AND (%s::text[] IS NULL OR TRIM(c.country_iso2) = ANY(%s::text[]))
      AND EXISTS (
          SELECT 1
          FROM events e
          WHERE e.cluster_id = d.cluster_id
            AND e.root_code = %s::text
      )
    ORDER BY c.event_date ASC, d.cluster_id ASC, c.chunk_id ASC
    LIMIT %s
"""


async def chronological_event_retrieve_with_total(
    conn: psycopg.AsyncConnection[Any],
    *,
    auth_ctx: RequestAuthContext,
    filters: QueryFilters,
    top_k: int = 20,
) -> tuple[list[RetrievedChunk], int]:
    """Retrieve ACL-authorized GDELT event cards chronologically alongside exact match count."""
    if top_k <= 0:
        raise ValueError("top_k must be >= 1")
    if not filters.root_code:
        return [], 0
    roles = list(allowed_roles(auth_ctx.role))
    countries = [c.strip().upper() for c in filters.countries] if filters.countries else None
    params: tuple[Any, ...] = (
        auth_ctx.tenant_id,
        roles,
        filters.date_from,
        filters.date_from,
        filters.date_to,
        filters.date_to,
        countries,
        countries,
        filters.root_code,
        top_k,
    )
    async with tenant_tx(conn, auth_ctx):
        async with conn.cursor() as cur:
            await cur.execute(_CHRONO_EVENT_SQL, params)
            rows = await cur.fetchall()

    out: list[RetrievedChunk] = []
    total_matched = len(rows)
    for row in rows:
        if len(row) > 14 and row[14] is not None:
            total_matched = max(total_matched, int(row[14]))
        out.append(
            RetrievedChunk(
                chunk_id=row[0],
                doc_id=row[1],
                tenant_id=str(row[2]),
                access_role=str(row[3]),
                source_type=str(row[4]),
                source_uri=str(row[5] or ""),
                title=str(row[6] or ""),
                chunk_index=int(row[7]),
                text=str(row[8]),
                token_count=int(row[9]),
                event_date=row[10],
                country_iso2=str(row[11]) if row[11] is not None else None,
                cosine_similarity=1.0,
                rrf_score=1.0,
                untrusted_text=bool(row[12]),
                is_adversarial=bool(row[13]),
            )
        )
    return out, total_matched


async def chronological_event_retrieve(
    conn: psycopg.AsyncConnection[Any],
    *,
    auth_ctx: RequestAuthContext,
    filters: QueryFilters,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Retrieve ACL-authorized GDELT event cards for a CAMEO root_code in chronological order."""
    hits, _ = await chronological_event_retrieve_with_total(
        conn,
        auth_ctx=auth_ctx,
        filters=filters,
        top_k=top_k,
    )
    return hits


_FTS_SQL_TEMPLATE = """
    WITH fts_hits AS (
        SELECT
            c.chunk_id,
            c.doc_id,
            c.tenant_id,
            c.access_role,
            c.source_type,
            c.title,
            c.chunk_index,
            c.text,
            c.token_count,
            c.event_date,
            c.country_iso2,
            ts_rank_cd(c.__TSV_COL__, q, 32)::double precision AS fts_score
        FROM chunks c,
             websearch_to_tsquery('english', %s) AS q
        WHERE c.deleted_at IS NULL
          AND c.__TSV_COL__ @@ q
          AND (
              (c.tenant_id = 'global_public' AND c.access_role = 'public')
              OR (c.tenant_id = %s AND c.access_role = ANY(%s))
          )
          AND (%s::date IS NULL OR c.event_date >= %s::date)
          AND (%s::date IS NULL OR c.event_date <= %s::date)
          AND (%s::text[] IS NULL OR TRIM(c.country_iso2) = ANY(%s::text[]))
          AND (%s::text[] IS NULL OR c.source_type = ANY(%s::text[]))
          AND (
              %s::text IS NULL
              OR EXISTS (
                  SELECT 1
                  FROM documents d_rc
                  JOIN events e_rc ON e_rc.cluster_id = d_rc.cluster_id
                  WHERE d_rc.doc_id = c.doc_id
                    AND e_rc.root_code = %s::text
              )
          )
        ORDER BY fts_score DESC, c.chunk_id ASC
        LIMIT %s
    )
    SELECT
        fh.chunk_id,
        fh.doc_id,
        fh.tenant_id,
        fh.access_role,
        fh.source_type,
        d.source_uri,
        fh.title,
        fh.chunk_index,
        fh.text,
        fh.token_count,
        fh.event_date,
        fh.country_iso2,
        fh.fts_score,
        d.untrusted_text,
        d.is_adversarial
    FROM fts_hits fh
    JOIN documents d ON d.doc_id = fh.doc_id AND d.deleted_at IS NULL
    ORDER BY fh.fts_score DESC, fh.chunk_id ASC
"""

_FTS_SQL_MAP: dict[str, str] = {
    col: _FTS_SQL_TEMPLATE.replace("__TSV_COL__", col) for col in _ALLOWED_TSV_COLUMNS
}


async def _run_fts_query(
    conn: psycopg.AsyncConnection[Any],
    *,
    tsquery_input: str,
    auth_ctx: RequestAuthContext,
    top_k: int,
    filters: QueryFilters | None,
    source_types: Sequence[str] | None,
    tsv_column: str,
) -> list[RetrievedChunk]:
    roles = list(allowed_roles(auth_ctx.role))
    date_from = filters.date_from if filters is not None else None
    date_to = filters.date_to if filters is not None else None
    countries = (
        [c.strip().upper() for c in filters.countries]
        if filters is not None and filters.countries
        else None
    )
    src_types = list(source_types) if source_types else None
    root_code = filters.root_code if filters is not None else None

    sql = _FTS_SQL_MAP[tsv_column]
    params: tuple[Any, ...] = (
        tsquery_input,
        auth_ctx.tenant_id,
        roles,
        date_from,
        date_from,
        date_to,
        date_to,
        countries,
        countries,
        src_types,
        src_types,
        root_code,
        root_code,
        top_k,
    )
    async with tenant_tx(conn, auth_ctx):
        async with conn.cursor() as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()

    out: list[RetrievedChunk] = []
    for row in rows:
        raw_score = (
            float(row[12]) if row[12] is not None and not math.isnan(float(row[12])) else 0.0
        )
        out.append(
            RetrievedChunk(
                chunk_id=row[0],
                doc_id=row[1],
                tenant_id=str(row[2]),
                access_role=str(row[3]),
                source_type=str(row[4]),
                source_uri=str(row[5] or ""),
                title=str(row[6] or ""),
                chunk_index=int(row[7]),
                text=str(row[8]),
                token_count=int(row[9]),
                event_date=row[10],
                country_iso2=str(row[11]) if row[11] is not None else None,
                cosine_similarity=0.0,
                fts_score=round(raw_score, 6),
                untrusted_text=bool(row[13]),
                is_adversarial=bool(row[14]),
            )
        )
    return out


async def fts_retrieve(
    conn: psycopg.AsyncConnection[Any],
    *,
    query: str,
    auth_ctx: RequestAuthContext,
    top_k: int = 20,
    filters: QueryFilters | None = None,
    source_types: Sequence[str] | None = None,
    tsv_column: str = "tsv",
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks using PostgreSQL FTS (`ts_rank_cd`) with ACL & metadata SQL filters."""
    if top_k <= 0:
        raise ValueError("top_k must be >= 1")
    if tsv_column not in _ALLOWED_TSV_COLUMNS:
        raise ValueError(f"Unsupported tsvector column: {tsv_column!r}")
    clean_q = query.strip()
    if not clean_q:
        return []

    strict_hits = await _run_fts_query(
        conn,
        tsquery_input=clean_q,
        auth_ctx=auth_ctx,
        top_k=top_k,
        filters=filters,
        source_types=source_types,
        tsv_column=tsv_column,
    )
    if len(strict_hits) >= top_k:
        return strict_hits[:top_k]

    or_q = _salient_or_websearch(clean_q)
    if not or_q:
        return strict_hits

    broad_hits = await _run_fts_query(
        conn,
        tsquery_input=or_q,
        auth_ctx=auth_ctx,
        top_k=top_k,
        filters=filters,
        source_types=source_types,
        tsv_column=tsv_column,
    )
    seen_ids: set[uuid.UUID] = {c.chunk_id for c in strict_hits}
    merged = list(strict_hits)
    for item in broad_hits:
        if item.chunk_id not in seen_ids:
            seen_ids.add(item.chunk_id)
            merged.append(item)
        if len(merged) >= top_k:
            break
    return merged[:top_k]
