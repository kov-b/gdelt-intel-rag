"""ACL-predicated dense retrieval via pgvector HNSW iterative scan (§P2.2, S2, S3)."""

from __future__ import annotations

import datetime as dt
import math
import uuid
from collections.abc import Sequence
from typing import Any

import psycopg
from pgvector.psycopg import register_vector_async
from pydantic import BaseModel, Field

from gdelt_intel.auth.context import RequestAuthContext, allowed_roles
from gdelt_intel.db.rls import tenant_tx


class RetrievedChunk(BaseModel):
    """Single retrieved text chunk with ACL metadata and cosine similarity."""

    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    tenant_id: str
    access_role: str
    source_type: str
    source_uri: str = ""
    title: str = ""
    chunk_index: int = 0
    text: str
    token_count: int = Field(default=0, ge=0)
    event_date: dt.date | None = None
    country_iso2: str | None = None
    cosine_similarity: float
    untrusted_text: bool = False
    is_adversarial: bool = False


async def dense_retrieve(
    conn: psycopg.AsyncConnection[Any],
    *,
    query_embedding: Sequence[float],
    auth_ctx: RequestAuthContext,
    top_k: int = 5,
    ef_search: int = 40,
    iterative_scan: str = "relaxed_order",
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks by cosine similarity with SQL ACL pre-filter inside `tenant_tx`."""
    if top_k <= 0:
        raise ValueError("top_k must be >= 1")
    norm_sq = sum(float(v) * float(v) for v in query_embedding)
    if norm_sq <= 0.0 or math.isnan(norm_sq):
        raise ValueError("query_embedding must have positive finite L2 norm")

    vec = [float(v) for v in query_embedding]
    roles = list(allowed_roles(auth_ctx.role))
    await register_vector_async(conn)

    sql = """
        WITH top_chunks AS (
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
                (1.0 - (c.embedding <=> %s::vector)) AS cosine_similarity
            FROM chunks c
            WHERE c.deleted_at IS NULL
              AND (
                  (c.tenant_id = 'global_public' AND c.access_role = 'public')
                  OR (c.tenant_id = %s AND c.access_role = ANY(%s))
              )
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
        )
        SELECT
            tc.chunk_id,
            tc.doc_id,
            tc.tenant_id,
            tc.access_role,
            tc.source_type,
            d.source_uri,
            tc.title,
            tc.chunk_index,
            tc.text,
            tc.token_count,
            tc.event_date,
            tc.country_iso2,
            tc.cosine_similarity,
            d.untrusted_text,
            d.is_adversarial
        FROM top_chunks tc
        JOIN documents d ON d.doc_id = tc.doc_id AND d.deleted_at IS NULL
        ORDER BY tc.cosine_similarity DESC
    """

    async with tenant_tx(conn, auth_ctx):
        async with conn.cursor() as cur:
            await cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            if iterative_scan in ("relaxed_order", "strict_order"):
                await cur.execute(f"SET LOCAL hnsw.iterative_scan = {iterative_scan}")
            await cur.execute(sql, (vec, auth_ctx.tenant_id, roles, vec, top_k))
            rows = await cur.fetchall()

    results: list[RetrievedChunk] = []
    for row in rows:
        sim = float(row[12]) if row[12] is not None and not math.isnan(float(row[12])) else 0.0
        results.append(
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
                cosine_similarity=round(sim, 6),
                untrusted_text=bool(row[13]),
                is_adversarial=bool(row[14]),
            )
        )
    return results
