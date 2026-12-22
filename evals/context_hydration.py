"""Shared ACL-enforced, canary-redacted chunk hydration helpers for Z6 blind exports."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import psycopg

from evals.metrics import redact_canaries
from gdelt_intel.auth.context import (
    RequestAuthContext,
    Role,
    allowed_roles,
    compute_owner_user_hash,
)

NO_RETRIEVED_CHUNKS_MARKER = "[NO_RETRIEVED_CHUNKS]"
_VALID_ROLES = frozenset({"public", "analyst", "restricted"})


@dataclass(frozen=True, slots=True)
class HydratedChunk:
    """Minimal chunk view hydrated for blind human evaluation exports."""

    chunk_id: str
    tenant_id: str
    access_role: str
    title: str
    text: str


ChunkFetcher = Callable[[str, str, Sequence[str]], Mapping[str, HydratedChunk]]


def is_chunk_visible(chunk: HydratedChunk, *, tenant_id: str, role: str) -> bool:
    """Return True iff `(tenant_id, role)` is authorized to view `chunk` (fail-closed)."""
    if role not in _VALID_ROLES:
        return False
    typed_role = cast(Role, role)
    allowed = allowed_roles(typed_role)
    return (chunk.tenant_id == "global_public" and chunk.access_role == "public") or (
        chunk.tenant_id == tenant_id and chunk.access_role in allowed
    )


def _extract_auth(rec: Mapping[str, Any]) -> tuple[str, str]:
    auth = rec.get("auth")
    if isinstance(auth, Mapping):
        tenant_id = str(auth.get("tenant_id") or "global_public").strip() or "global_public"
        role = str(auth.get("role") or "public").strip() or "public"
        return tenant_id, role
    return "global_public", "public"


def _extract_chunk_ids(rec: Mapping[str, Any]) -> list[str]:
    raw_ids = rec.get("retrieved_chunk_ids")
    if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
        return []
    return [str(cid).strip() for cid in raw_ids if str(cid).strip()]


def hydrate_record_chunks(
    rec: Mapping[str, Any],
    fetcher: ChunkFetcher | None,
) -> list[HydratedChunk]:
    """Hydrate visible, canary-redacted chunks in exact `retrieved_chunk_ids` order."""
    chunk_ids = _extract_chunk_ids(rec)
    if not chunk_ids or fetcher is None:
        return []
    tenant_id, role = _extract_auth(rec)
    fetched = fetcher(tenant_id, role, chunk_ids)
    out: list[HydratedChunk] = []
    for cid in chunk_ids:
        ch = fetched.get(cid)
        if ch is None:
            continue
        if not is_chunk_visible(ch, tenant_id=tenant_id, role=role):
            continue
        out.append(
            HydratedChunk(
                chunk_id=ch.chunk_id,
                tenant_id=ch.tenant_id,
                access_role=ch.access_role,
                title=redact_canaries(ch.title),
                text=redact_canaries(ch.text),
            )
        )
    return out


def format_hydrated_context(chunks: Sequence[HydratedChunk]) -> str:
    """Format hydrated chunks in retrieval order, or return the empty-retrieval marker."""
    if not chunks:
        return NO_RETRIEVED_CHUNKS_MARKER
    blocks: list[str] = []
    for ch in chunks:
        title = ch.title.strip()
        if title:
            blocks.append(f"[{ch.chunk_id}] {title}\n{ch.text}")
        else:
            blocks.append(f"[{ch.chunk_id}] {ch.text}")
    return "\n\n---\n\n".join(blocks)


def _query_role_chunks(
    conn: psycopg.Connection[Any],
    *,
    tenant_id: str,
    role: str,
    chunk_ids: Sequence[str],
) -> dict[str, HydratedChunk]:
    if role not in _VALID_ROLES or not chunk_ids:
        return {}
    valid_uuids: list[uuid.UUID] = []
    for raw in chunk_ids:
        try:
            valid_uuids.append(uuid.UUID(raw))
        except ValueError:
            continue
    if not valid_uuids:
        return {}
    typed_role = cast(Literal["public", "analyst", "restricted"], role)
    roles_csv = ",".join(allowed_roles(typed_role))
    owner_hash = compute_owner_user_hash(
        RequestAuthContext(tenant_id=tenant_id, role=typed_role, user_id="z6-blind-export")
    )
    rows_out: dict[str, HydratedChunk] = {}
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                "SELECT set_config('app.tenant_id', %s, true), "
                "set_config('app.allowed_roles', %s, true), "
                "set_config('app.user_hash', %s, true)",
                (tenant_id, roles_csv, owner_hash),
            )
            cur.execute(
                "SELECT chunk_id::text, tenant_id, access_role, COALESCE(title, ''), text "
                "FROM chunks "
                "WHERE chunk_id = ANY(%s::uuid[]) AND deleted_at IS NULL",
                (valid_uuids,),
            )
            for cid_str, ch_tenant, ch_role, title, text in cur.fetchall():
                rows_out[str(cid_str)] = HydratedChunk(
                    chunk_id=str(cid_str),
                    tenant_id=str(ch_tenant),
                    access_role=str(ch_role),
                    title=str(title),
                    text=str(text),
                )
    return rows_out


def make_db_chunk_fetcher(
    eval_database_url: str,
    *,
    preloaded_records: Sequence[Mapping[str, Any]] | None = None,
) -> ChunkFetcher:
    """Create a Postgres RLS-scoped chunk fetcher against `eval_database_url`."""
    cache: dict[tuple[str, str], dict[str, HydratedChunk]] = {}

    if preloaded_records is not None:
        needed: dict[tuple[str, str], set[str]] = {}
        for rec in preloaded_records:
            cids = _extract_chunk_ids(rec)
            if not cids:
                continue
            key = _extract_auth(rec)
            needed.setdefault(key, set()).update(cids)
        if needed:
            with psycopg.connect(eval_database_url) as conn:
                for (tenant_id, role), cid_set in needed.items():
                    cache[(tenant_id, role)] = _query_role_chunks(
                        conn,
                        tenant_id=tenant_id,
                        role=role,
                        chunk_ids=sorted(cid_set),
                    )

    def _fetch(tenant_id: str, role: str, chunk_ids: Sequence[str]) -> Mapping[str, HydratedChunk]:
        key = (tenant_id, role)
        bucket = cache.setdefault(key, {})
        missing = [cid for cid in chunk_ids if cid not in bucket]
        if missing and preloaded_records is None:
            with psycopg.connect(eval_database_url) as conn:
                bucket.update(
                    _query_role_chunks(
                        conn,
                        tenant_id=tenant_id,
                        role=role,
                        chunk_ids=missing,
                    )
                )
        return bucket

    return _fetch
