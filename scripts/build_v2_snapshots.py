#!/usr/bin/env python3
"""Build Phase Z5 snapshots `snap_train_v2` and `snap_v2` with event clusters and halfvec(384)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import subprocess
import time
import uuid
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
import numpy as np
import psycopg
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector_async

from gdelt_intel.config import Settings
from gdelt_intel.db.migrate import apply_migrations
from gdelt_intel.ingestion.cards import (
    EventCluster,
    cluster_events,
    filter_significant,
    render_cluster_card_v2,
)
from gdelt_intel.ingestion.chunker import TokenChunker
from gdelt_intel.ingestion.embedder import FastEmbedder
from gdelt_intel.ingestion.loaders import DocumentRecord
from gdelt_intel.ingestion.parsers import (
    ParsedEvent,
    parse_events_zip,
    parse_gkg_titles_zip,
)
from gdelt_intel.ingestion.reference import ReferenceTables, load_reference_tables
from gdelt_intel.ingestion.slots import build_slot_url
from gdelt_intel.ingestion.tenant_docs import load_tenant_document_records, parse_tenant_markdown

_DOCKER_BIN = "/Applications/Docker.app/Contents/Resources/bin/docker"
_APP_ROLES = ("app_writer", "app_reader", "app_checkpoint", "app_auditor", "app_maint")
_WORKER_MODEL: TextEmbedding | None = None


def _embed_worker_init(model_name: str, cache_dir: str) -> None:
    global _WORKER_MODEL
    _WORKER_MODEL = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=4)


def _embed_worker_chunk(task: tuple[list[int], list[str]]) -> tuple[list[int], list[list[float]]]:
    indices, texts = task
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker embedding model not initialized")
    vecs: list[list[float]] = []
    for raw in _WORKER_MODEL.embed(texts, batch_size=32):
        arr = np.asarray(raw, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        vecs.append(arr.tolist())
    return indices, vecs


def _parallel_embed_length_sorted(
    texts: list[str],
    *,
    model_name: str,
    cache_dir: Path,
    workers: int = 2,
    sub_batch: int = 512,
) -> list[list[float]]:
    if not texts:
        return []
    sorted_pairs = sorted(enumerate(texts), key=lambda p: len(p[1]))
    embeddings: list[list[float]] = [[] for _ in texts]
    batches: list[tuple[list[int], list[str]]] = []
    for i in range(0, len(sorted_pairs), sub_batch):
        sl = sorted_pairs[i : i + sub_batch]
        batches.append(([idx for idx, _ in sl], [txt for _, txt in sl]))

    t0 = time.perf_counter()
    done = 0
    print(
        f"Embedding {len(texts)} chunks across {workers} CPU workers (length-sorted)...",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_embed_worker_init,
        initargs=(model_name, str(cache_dir)),
    ) as pool:
        for indices, vecs in pool.map(_embed_worker_chunk, batches):
            for idx, vec in zip(indices, vecs, strict=True):
                embeddings[idx] = vec
            done += len(indices)
            if done == len(texts) or done % 2048 < sub_batch:
                elapsed = max(0.1, time.perf_counter() - t0)
                print(
                    f"  embedded {done}/{len(texts)} chunks ({done / elapsed:.1f} chunks/s)",
                    flush=True,
                )
    return embeddings


def _docker_bin() -> str:
    return _DOCKER_BIN if os.path.exists(_DOCKER_BIN) else "docker"


def _db_dsn(
    base_dsn: str,
    db_name: str,
    *,
    user: str | None = None,
    password: str | None = None,
) -> str:
    parsed = urlparse(base_dsn)
    netloc = parsed.netloc
    if user is not None and password is not None:
        host_port = netloc.split("@")[-1]
        netloc = f"{user}:{password}@{host_port}"
    return urlunparse(parsed._replace(netloc=netloc, path=f"/{db_name}"))


def _ensure_database_ready(
    *,
    settings: Settings,
    db_name: str,
    migrations_dir: Path,
) -> None:
    """Create DB if absent, grant schema roles matching `db/roles.sql`, and apply migrations."""
    if not db_name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe database identifier: {db_name!r}")
    su_dsn = _db_dsn(
        settings.database_url_owner.get_secret_value(),
        "postgres",
        user="postgres",
        password=settings.postgres_password.get_secret_value(),
    )
    with psycopg.connect(su_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
            if cur.fetchone() is None:
                cur.execute(f'CREATE DATABASE "{db_name}" OWNER app_owner')

    db_su_dsn = _db_dsn(
        settings.database_url_owner.get_secret_value(),
        db_name,
        user="postgres",
        password=settings.postgres_password.get_secret_value(),
    )
    with psycopg.connect(db_su_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("ALTER SCHEMA public OWNER TO app_owner")
            cur.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
            roles_csv = ", ".join(_APP_ROLES)
            cur.execute(f'GRANT CONNECT ON DATABASE "{db_name}" TO {roles_csv}')
            cur.execute(f"GRANT USAGE ON SCHEMA public TO {roles_csv}")
            cur.execute("GRANT CREATE ON SCHEMA public TO app_owner")
            cur.execute(
                "ALTER DEFAULT PRIVILEGES FOR ROLE app_owner IN SCHEMA public "
                "REVOKE ALL ON TABLES FROM PUBLIC"
            )

    owner_dsn = _db_dsn(settings.database_url_owner.get_secret_value(), db_name)
    apply_migrations(owner_dsn, migrations_dir)

    with psycopg.connect(db_su_dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO app_maint")
            cur.execute("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO app_maint")


def _date_slots_for_day(day: dt.date, *, step_hours: int) -> list[dt.datetime]:
    slots: list[dt.datetime] = []
    hour = 0
    while hour < 24:
        slots.append(dt.datetime(day.year, day.month, day.day, hour, 0, tzinfo=dt.UTC))
        hour += step_hours
    return slots


def _extra_half_slots_for_day(day: dt.date) -> list[dt.datetime]:
    return [dt.datetime(day.year, day.month, day.day, h, 30, tzinfo=dt.UTC) for h in (1, 7, 13, 19)]


async def _fetch_bytes(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
) -> bytes | None:
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.get(url, timeout=30.0)
                if resp.status_code == 404:
                    return None
                if resp.status_code in {429, 502, 503, 504} and attempt < 2:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    return None
                return resp.content
            except httpx.HTTPError:
                if attempt == 2:
                    return None
                await asyncio.sleep(1.0 * (attempt + 1))
    return None


async def _collect_day_clusters(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    *,
    day: dt.date,
    window_start: dt.date,
    window_end: dt.date,
    base_url: str,
    refs: ReferenceTables,
    step_hours: int,
    min_day_clusters: int,
    max_day_clusters: int,
    with_gkg: bool = True,
) -> tuple[list[EventCluster], int, int]:
    """Download slots for one day, parse significant events + GKG titles, and cluster."""
    slots = _date_slots_for_day(day, step_hours=step_hours)
    sig_events: list[ParsedEvent] = []
    gkg_titles: dict[str, tuple[str | None, tuple[str, ...]]] = {}
    slots_ok = 0

    async def _one_slot(
        slot_ts: dt.datetime, *, fetch_gkg_slot: bool
    ) -> tuple[list[ParsedEvent], dict[str, str]]:
        exp_url = build_slot_url(base_url, slot_ts, "export")
        exp_bytes = await _fetch_bytes(client, sem, exp_url)
        if exp_bytes is None:
            return [], {}
        parsed = parse_events_zip(exp_bytes, refs)
        root_in_window = [
            ev
            for ev in filter_significant(parsed.rows, min_num_sources=1)
            if window_start <= ev.event_date <= window_end
        ]
        titles_map: dict[str, str] = {}
        if fetch_gkg_slot and root_in_window:
            gkg_url = build_slot_url(base_url, slot_ts, "gkg")
            gkg_bytes = await _fetch_bytes(client, sem, gkg_url)
            if gkg_bytes is not None:
                titles_map, _ = parse_gkg_titles_zip(gkg_bytes)
        return root_in_window, titles_map

    results = await asyncio.gather(
        *(_one_slot(s, fetch_gkg_slot=(with_gkg and s.hour % 6 == 0)) for s in slots)
    )
    for sig, tmap in results:
        if sig:
            slots_ok += 1
            sig_events.extend(sig)
        for u, title in tmap.items():
            if u not in gkg_titles:
                gkg_titles[u] = (title, ())

    clusters = cluster_events(sig_events, gkg_meta_by_url=gkg_titles)
    if len(clusters) < min_day_clusters:
        extra_res = await asyncio.gather(
            *(_one_slot(s, fetch_gkg_slot=False) for s in _extra_half_slots_for_day(day))
        )
        for sig, tmap in extra_res:
            if sig:
                slots_ok += 1
                sig_events.extend(sig)
            for u, title in tmap.items():
                if u not in gkg_titles:
                    gkg_titles[u] = (title, ())
        clusters = cluster_events(sig_events, gkg_meta_by_url=gkg_titles)

    if len(clusters) > max_day_clusters:
        clusters = clusters[:max_day_clusters]
    return clusters, slots_ok, len(sig_events)


async def _collect_window_clusters(
    *,
    start_date: dt.date,
    end_date: dt.date,
    base_url: str,
    user_agent: str,
    refs: ReferenceTables,
    step_hours: int,
    min_day_clusters: int,
    max_day_clusters: int,
    concurrency: int = 8,
) -> tuple[list[EventCluster], dict[str, Any]]:
    days: list[dt.date] = []
    cur = start_date
    while cur <= end_date:
        days.append(cur)
        cur += dt.timedelta(days=1)

    sem = asyncio.Semaphore(concurrency)
    all_clusters: dict[str, EventCluster] = {}
    slots_ok_total = 0
    sig_events_total = 0

    headers = {"User-Agent": user_agent}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        for idx in range(0, len(days), 3):
            batch_days = days[idx : idx + 3]
            day_results = await asyncio.gather(
                *(
                    _collect_day_clusters(
                        client,
                        sem,
                        day=d,
                        window_start=start_date,
                        window_end=end_date,
                        base_url=base_url,
                        refs=refs,
                        step_hours=step_hours,
                        min_day_clusters=min_day_clusters,
                        max_day_clusters=max_day_clusters,
                    )
                    for d in batch_days
                )
            )
            for d_clusters, ok_cnt, ev_cnt in day_results:
                slots_ok_total += ok_cnt
                sig_events_total += ev_cnt
                for c in d_clusters:
                    prev = all_clusters.get(c.cluster_id)
                    if prev is None or c.total_mentions > prev.total_mentions:
                        all_clusters[c.cluster_id] = c

    ordered = sorted(all_clusters.values(), key=lambda c: (-c.total_mentions, c.cluster_id))
    stats = {
        "days": len(days),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "slots_ok": slots_ok_total,
        "significant_events_parsed": sig_events_total,
        "unique_clusters": len(ordered),
    }
    print(f"Fetched GDELT window {start_date}..{end_date}: {stats}", flush=True)
    return ordered, stats


async def _bulk_load_v2_db(
    *,
    writer_dsn: str,
    clusters: list[EventCluster],
    tenant_records: list[DocumentRecord],
    embedder: FastEmbedder,
    refs: ReferenceTables,
    chunker: TokenChunker,
) -> dict[str, int]:
    """Render cluster cards, length-sort & embed, and bulk-insert with `halfvec(384)`."""
    rendered_pairs: list[tuple[EventCluster, DocumentRecord]] = []
    for cl in clusters:
        card = render_cluster_card_v2(cl, refs)
        rep = cl.representative
        doc_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"gdelt-cluster-v2:{cl.cluster_id}")
        chunks = chunker.chunk_document(card.text)
        rec = DocumentRecord(
            doc_id=doc_uuid,
            tenant_id="global_public",
            access_role="public",
            source_type="gdelt_event",
            source_uri=rep.source_url,
            title=card.title,
            event_date=rep.event_date,
            country_iso2=rep.action_country_iso2,
            content_sha256=card.content_sha256,
            untrusted_text=card.untrusted_text,
            is_adversarial=False,
            chunks=chunks,
            cluster_id=cl.cluster_id,
            source_licence="CC0-1.0",
            writer_model="source_original",
            training_eligible=True,
        )
        rendered_pairs.append((cl, rec))

    raw_records = [r for _, r in rendered_pairs] + tenant_records
    seen_doc_keys: set[tuple[str, str]] = set()
    all_records: list[DocumentRecord] = []
    for rec in raw_records:
        dkey = (rec.tenant_id, rec.content_sha256)
        if dkey in seen_doc_keys:
            continue
        seen_doc_keys.add(dkey)
        all_records.append(rec)
    all_texts = [ch.text for rec in all_records for ch in rec.chunks]
    embeddings = await asyncio.to_thread(
        _parallel_embed_length_sorted,
        all_texts,
        model_name=embedder.model_name,
        cache_dir=Path(".cache/fastembed"),
        workers=2,
        sub_batch=512,
    )

    event_rows: list[tuple[Any, ...]] = []
    seen_event_ids: set[int] = set()
    for cl, _ in rendered_pairs:
        ev = cl.representative
        if ev.event_id in seen_event_ids:
            continue
        seen_event_ids.add(ev.event_id)
        event_rows.append(
            (
                ev.event_id,
                ev.event_date,
                ev.date_added,
                ev.actor1_code,
                ev.actor1_name,
                ev.actor1_country_iso2,
                ev.actor2_code,
                ev.actor2_name,
                ev.actor2_country_iso2,
                ev.is_root_event,
                ev.event_code,
                ev.base_code,
                ev.root_code,
                ev.quad_class,
                ev.goldstein,
                ev.avg_tone,
                ev.num_mentions,
                ev.num_sources,
                ev.num_articles,
                ev.action_country_iso2,
                ev.action_geo_name,
                ev.action_lat,
                ev.action_lon,
                ev.source_url,
                cl.cluster_id,
            )
        )

    doc_rows: list[tuple[Any, ...]] = []
    chunk_rows: list[tuple[Any, ...]] = []
    offset = 0
    for rec in all_records:
        doc_rows.append(
            (
                rec.doc_id,
                rec.tenant_id,
                rec.access_role,
                rec.source_type,
                rec.source_uri,
                rec.title,
                rec.event_date,
                rec.country_iso2,
                rec.content_sha256,
                rec.untrusted_text,
                rec.is_adversarial,
                rec.cluster_id,
                rec.source_licence,
                rec.writer_model,
                rec.training_eligible,
            )
        )
        for ch in rec.chunks:
            vec = embeddings[offset]
            offset += 1
            chunk_id = uuid.uuid5(rec.doc_id, f"chunk:{ch.chunk_index}")
            chunk_rows.append(
                (
                    chunk_id,
                    rec.doc_id,
                    rec.tenant_id,
                    rec.access_role,
                    rec.event_date,
                    rec.country_iso2,
                    rec.source_type,
                    rec.title,
                    ch.chunk_index,
                    ch.text,
                    ch.token_count,
                    vec,
                    vec,
                    embedder.model_name,
                    "v2",
                )
            )

    event_sql = """
        INSERT INTO events (
            event_id, event_date, date_added,
            actor1_code, actor1_name, actor1_country_iso2,
            actor2_code, actor2_name, actor2_country_iso2,
            is_root_event, event_code, base_code, root_code,
            quad_class, goldstein, avg_tone,
            num_mentions, num_sources, num_articles,
            action_country_iso2, action_geo_name,
            action_lat, action_lon, source_url, cluster_id
        ) VALUES (
            %s, %s, %s,
            %s, %s, %s,
            %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s,
            %s, %s, %s,
            %s, %s,
            %s, %s, %s, %s
        )
        ON CONFLICT (event_id) DO NOTHING
    """
    doc_sql = """
        INSERT INTO documents (
            doc_id, tenant_id, access_role, source_type,
            source_uri, title, event_date, country_iso2,
            content_sha256, untrusted_text, is_adversarial,
            cluster_id, source_licence, writer_model, training_eligible
        ) VALUES (
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s,
            %s, %s, %s, %s
        )
        ON CONFLICT (tenant_id, content_sha256) DO NOTHING
    """
    chunk_sql = """
        INSERT INTO chunks (
            chunk_id, doc_id, tenant_id, access_role,
            event_date, country_iso2, source_type, title,
            chunk_index, text, token_count, embedding,
            embedding_half, embed_model, embed_version
        ) VALUES (
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s::halfvec(384), %s, %s
        )
        ON CONFLICT (doc_id, chunk_index) DO NOTHING
    """

    async with await psycopg.AsyncConnection.connect(writer_dsn) as conn:
        await register_vector_async(conn)
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute("SET LOCAL statement_timeout = 0")
                for b in range(0, len(event_rows), 1000):
                    await cur.executemany(event_sql, event_rows[b : b + 1000])
                for b in range(0, len(doc_rows), 1000):
                    await cur.executemany(doc_sql, doc_rows[b : b + 1000])
                for b in range(0, len(chunk_rows), 500):
                    await cur.executemany(chunk_sql, chunk_rows[b : b + 500])

    return {
        "events_attempted": len(event_rows),
        "documents_attempted": len(doc_rows),
        "chunks_attempted": len(chunk_rows),
    }


def _dump_and_inspect(
    *,
    settings: Settings,
    db_name: str,
    snap_id: str,
    snap_dir: Path,
    window_meta: dict[str, Any],
    fetch_stats: dict[str, Any],
    measure_halfvec_report: Path | None = None,
    container_name: str = "gdelt-intel-postgres",
) -> Path:
    snap_dir.mkdir(parents=True, exist_ok=True)
    maint_dsn = _db_dsn(settings.database_url_maint.get_secret_value(), db_name)
    su_dsn = _db_dsn(
        settings.database_url_owner.get_secret_value(),
        db_name,
        user="postgres",
        password=settings.postgres_password.get_secret_value(),
    )

    with psycopg.connect(su_dsn, autocommit=True) as su_conn:
        with su_conn.cursor() as cur:
            cur.execute("VACUUM ANALYZE documents")
            cur.execute("VACUUM ANALYZE chunks")
            cur.execute("VACUUM ANALYZE events")

    with psycopg.connect(maint_dsn) as conn:
        with conn.cursor() as cur:
            table_counts: dict[str, int] = {}
            for tbl in ("tenants", "documents", "chunks", "events"):
                cur.execute(f"SELECT count(*) FROM {tbl}")  # noqa: S608
                row = cur.fetchone()
                table_counts[tbl] = int(row[0]) if row else 0

            cur.execute(
                """
                SELECT tenant_id, access_role, count(*)
                FROM documents
                WHERE deleted_at IS NULL
                GROUP BY tenant_id, access_role
                ORDER BY tenant_id, access_role
                """
            )
            by_tenant_role: dict[str, dict[str, int]] = {}
            for tid, role, cnt in cur.fetchall():
                by_tenant_role.setdefault(str(tid), {})[str(role)] = int(cnt)

            cur.execute(
                """
                SELECT source_licence, count(*)
                FROM documents
                WHERE deleted_at IS NULL
                GROUP BY source_licence
                ORDER BY source_licence
                """
            )
            by_licence = {str(r[0] or "unset"): int(r[1]) for r in cur.fetchall()}

            cur.execute(
                """
                SELECT source_type, count(*)
                FROM documents
                WHERE deleted_at IS NULL
                GROUP BY source_type
                ORDER BY source_type
                """
            )
            by_source = {str(r[0]): int(r[1]) for r in cur.fetchall()}

            cur.execute(
                """
                SELECT
                    count(*) FILTER (WHERE writer_model ILIKE '%%gemini%%'),
                    count(*) FILTER (WHERE training_eligible = false)
                FROM documents
                WHERE deleted_at IS NULL
                """
            )
            l1_row = cur.fetchone()
            gemini_cnt = int(l1_row[0]) if l1_row else 0
            non_train_cnt = int(l1_row[1]) if l1_row else 0

            cur.execute(
                """
                SELECT
                    COALESCE(SUM(pg_column_size(embedding)), 0),
                    COALESCE(SUM(pg_column_size(embedding_half)), 0),
                    COALESCE(AVG(pg_column_size(embedding)), 0),
                    COALESCE(AVG(pg_column_size(embedding_half)), 0),
                    COALESCE(pg_relation_size('idx_chunks_embedding_hnsw'), 0),
                    COALESCE(pg_relation_size('idx_chunks_embedding_half_hnsw'), 0),
                    pg_total_relation_size('chunks'),
                    pg_database_size(current_database())
                FROM chunks
                WHERE deleted_at IS NULL
                """
            )
            st = cur.fetchone()

    vec_bytes = int(st[0]) if st else 0
    half_bytes = int(st[1]) if st else 0
    vec_idx = int(st[4]) if st else 0
    half_idx = int(st[5]) if st else 0
    col_savings = round(1.0 - (half_bytes / vec_bytes), 4) if vec_bytes else 0.0
    idx_savings = round(1.0 - (half_idx / vec_idx), 4) if vec_idx else 0.0

    halfvec_stats = {
        "chunks_measured": table_counts["chunks"],
        "vector384_column_total_bytes": vec_bytes,
        "halfvec384_column_total_bytes": half_bytes,
        "vector384_avg_bytes_per_row": round(float(st[2]), 2) if st else 0.0,
        "halfvec384_avg_bytes_per_row": round(float(st[3]), 2) if st else 0.0,
        "column_storage_reduction_ratio": col_savings,
        "hnsw_vector384_index_bytes": vec_idx,
        "hnsw_halfvec384_index_bytes": half_idx,
        "hnsw_index_reduction_ratio": idx_savings,
        "chunks_total_relation_bytes": int(st[6]) if st else 0,
        "database_size_bytes": int(st[7]) if st else 0,
        "database_size_mb": round((int(st[7]) if st else 0) / (1000 * 1000), 2),
    }

    if measure_halfvec_report is not None:
        measure_halfvec_report.parent.mkdir(parents=True, exist_ok=True)
        measure_halfvec_report.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "kind": "halfvec_storage_benchmark",
                    "phase": "Z5.4",
                    "measured_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "database": db_name,
                    "snapshot_id": snap_id,
                    **halfvec_stats,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    dump_path = snap_dir / f"{snap_id}.dump"
    dump_cmd = [
        _docker_bin(),
        "exec",
        "-e",
        f"PGPASSWORD={settings.app_maint_password.get_secret_value()}",
        container_name,
        "pg_dump",
        "-U",
        "app_maint",
        "-d",
        db_name,
        "-Fc",
        "--no-owner",
    ]
    dump_bytes = subprocess.check_output(dump_cmd)
    dump_path.write_bytes(dump_bytes)
    dump_sha = hashlib.sha256(dump_bytes).hexdigest()
    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "ingest_run",
        "mode": "snapshot_v2",
        "snapshot_id": snap_id,
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "source_db": db_name,
        "dump_sha256": dump_sha,
        "dump_size_bytes": len(dump_bytes),
        "dump_size_mb": round(len(dump_bytes) / (1000 * 1000), 3),
        "windows": window_meta,
        "gdelt_fetch": fetch_stats,
        "table_counts": table_counts,
        "by_tenant_role": by_tenant_role,
        "by_source": by_source,
        "by_licence": by_licence,
        "l1_guard": {
            "gemini_doc_count": gemini_cnt,
            "non_training_eligible_count": non_train_cnt,
        },
        "halfvec_storage": halfvec_stats,
    }
    manifest_path = snap_dir / f"{snap_id}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


async def _run_build(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    settings = Settings()
    refs = load_reference_tables()
    embedder = FastEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_dir,
        batch_size=32,
        dim=settings.embedding_dim,
    )
    chunker = TokenChunker(embedder.get_tokenizer())

    for target_db in ("gdelt_rag_live", "gdelt_rag_eval", "gdelt_rag_train_v2", "gdelt_rag_v2"):
        _ensure_database_ready(settings=settings, db_name=target_db, migrations_dir=args.migrations)

    all_tenant_records = load_tenant_document_records(args.tenant_dir, chunker)
    train_tenant_records = [
        r
        for r in all_tenant_records
        if r.training_eligible and "gemini" not in r.writer_model.lower()
    ]
    if any(
        "gemini" in r.writer_model.lower() or not r.training_eligible for r in train_tenant_records
    ):
        raise RuntimeError("L1 violation in train_tenant_records")

    if args.rechunk_train_tenants:
        su_train = _db_dsn(
            settings.database_url_owner.get_secret_value(),
            "gdelt_rag_train_v2",
            user="postgres",
            password=settings.postgres_password.get_secret_value(),
        )
        with psycopg.connect(su_train, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE source_type = 'tenant_doc'")
        train_writer_dsn = _db_dsn(
            settings.database_url_writer.get_secret_value(), "gdelt_rag_train_v2"
        )
        await _bulk_load_v2_db(
            writer_dsn=train_writer_dsn,
            clusters=[],
            tenant_records=train_tenant_records,
            embedder=embedder,
            refs=refs,
            chunker=chunker,
        )
        prev_m = args.snap_dir / "snap_train_v2.manifest.json"
        prev_fetch = (
            json.loads(prev_m.read_text(encoding="utf-8")).get("gdelt_fetch", {})
            if prev_m.is_file()
            else {}
        )
        train_manifest = _dump_and_inspect(
            settings=settings,
            db_name="gdelt_rag_train_v2",
            snap_id="snap_train_v2",
            snap_dir=args.snap_dir,
            window_meta={"train_window": {"from": "2026-10-30", "to": "2026-11-12"}},
            fetch_stats=prev_fetch,
        )
        train_data = json.loads(train_manifest.read_text(encoding="utf-8"))
        print(f"Re-chunked {train_manifest}: {train_data['table_counts']}", flush=True)

    # 1. Build snap_train_v2 (earlier 14-day window: 2026-10-30 .. 2026-11-12)
    if not args.skip_train:
        train_clusters, train_fetch_stats = await _collect_window_clusters(
            start_date=dt.date(2026, 10, 30),
            end_date=dt.date(2026, 11, 12),
            base_url=str(settings.gdelt_base_url),
            user_agent=settings.gdelt_user_agent,
            refs=refs,
            step_hours=4,
            min_day_clusters=1100,
            max_day_clusters=1300,
            concurrency=10,
        )
        train_writer_dsn = _db_dsn(
            settings.database_url_writer.get_secret_value(), "gdelt_rag_train_v2"
        )
        await _bulk_load_v2_db(
            writer_dsn=train_writer_dsn,
            clusters=train_clusters,
            tenant_records=train_tenant_records,
            embedder=embedder,
            refs=refs,
            chunker=chunker,
        )
        train_manifest = _dump_and_inspect(
            settings=settings,
            db_name="gdelt_rag_train_v2",
            snap_id="snap_train_v2",
            snap_dir=args.snap_dir,
            window_meta={"train_window": {"from": "2026-10-30", "to": "2026-11-12"}},
            fetch_stats=train_fetch_stats,
        )
        train_data = json.loads(train_manifest.read_text(encoding="utf-8"))
        if train_data["l1_guard"]["gemini_doc_count"] != 0:
            raise RuntimeError("L1 failure: Gemini memo found in snap_train_v2!")
        if train_data["l1_guard"]["non_training_eligible_count"] != 0:
            raise RuntimeError("L1 failure: training_eligible=false doc found in snap_train_v2!")
        print(f"Built {train_manifest}: {train_data['table_counts']}")

    # 2. Build snap_v2 (30-day window: dev 2026-11-14..2026-12-03, test 2026-12-04..2026-12-13)
    if not args.skip_v2:
        v2_clusters, v2_fetch_stats = await _collect_window_clusters(
            start_date=dt.date(2026, 11, 14),
            end_date=dt.date(2026, 12, 13),
            base_url=str(settings.gdelt_base_url),
            user_agent=settings.gdelt_user_agent,
            refs=refs,
            step_hours=4,
            min_day_clusters=1680,
            max_day_clusters=1700,
            concurrency=10,
        )
        v2_writer_dsn = _db_dsn(settings.database_url_writer.get_secret_value(), "gdelt_rag_v2")
        await _bulk_load_v2_db(
            writer_dsn=v2_writer_dsn,
            clusters=v2_clusters,
            tenant_records=all_tenant_records,
            embedder=embedder,
            refs=refs,
            chunker=chunker,
        )
        v2_manifest = _dump_and_inspect(
            settings=settings,
            db_name="gdelt_rag_v2",
            snap_id="snap_v2",
            snap_dir=args.snap_dir,
            window_meta={
                "full_window": {"from": "2026-11-14", "to": "2026-12-13"},
                "dev_window": {"from": "2026-11-14", "to": "2026-12-03"},
                "test_window": {"from": "2026-12-04", "to": "2026-12-13"},
                "tenant_doc_split_counts": dict(
                    Counter("even_hash_dev_odd_test")  # placeholder overwritten below
                ),
            },
            fetch_stats=v2_fetch_stats,
            measure_halfvec_report=args.halfvec_report,
        )
        # Annotate exact tenant doc dev/test counts from parsed front-matter
        raw_v2 = json.loads(v2_manifest.read_text(encoding="utf-8"))
        dev_docs = 0
        test_docs = 0
        for md in sorted(args.tenant_dir.rglob("*.md")):
            fm, _ = parse_tenant_markdown(md)
            if fm.get("split_group") == "dev":
                dev_docs += 1
            else:
                test_docs += 1
        raw_v2["windows"]["tenant_doc_split_counts"] = {"dev": dev_docs, "test": test_docs}
        v2_manifest.write_text(json.dumps(raw_v2, indent=2) + "\n", encoding="utf-8")
        print(f"Built {v2_manifest}: {raw_v2['table_counts']}")

    print(f"Completed v2 snapshot build in {time.perf_counter() - t0:.1f}s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build snap_train_v2 and snap_v2 databases/dumps.")
    parser.add_argument("--tenant-dir", type=Path, default=Path("data/tenant_docs_v2"))
    parser.add_argument("--snap-dir", type=Path, default=Path("data/snapshots"))
    parser.add_argument("--migrations", type=Path, default=Path("db/migrations"))
    parser.add_argument(
        "--halfvec-report",
        type=Path,
        default=Path("reports/ingest/z5_halfvec_storage.json"),
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-v2", action="store_true")
    parser.add_argument("--rechunk-train-tenants", action="store_true")
    args = parser.parse_args(argv)
    asyncio.run(_run_build(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
