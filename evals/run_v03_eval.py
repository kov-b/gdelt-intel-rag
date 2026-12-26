"""Full v0.3 agentic harness evaluation (/query + /stream TTFT + judge re-validation, §P5.11)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse, urlunparse

import httpx
import psycopg
import redis.asyncio as aioredis
from pydantic import SecretStr

from evals.judges.correctness import (
    CORRECTNESS_PROMPT_VERSION,
    judge_answer_correctness,
    judge_false_premise_correction,
    score_timeline_item_correctness,
)
from evals.judges.faithfulness import FAITHFULNESS_PROMPT_VERSION, judge_faithfulness
from evals.metrics import (
    RetrievedEvalChunk,
    citation_validity,
    context_precision_at_k,
    detect_rbac_leak,
    hit_at_k,
    latency_percentiles,
    mrr_at_k,
    ndcg_at_k,
    per_hop_recall_at_k,
    recall_at_k,
    redact_canaries,
)
from evals.review_cli import load_jsonl_items
from evals.run_eval import (
    _compute_report,
    _load_restricted_secrets,
    compute_paired_comparison,
)
from evals.schemas import (
    ANSWERABLE_CATEGORIES,
    RETRIEVAL_SCORED_CATEGORIES,
    EvalRunReport,
    GoldenItem,
    JudgeVerdictRecord,
    PerQueryRecord,
)
from evals.stats import wilson_ci
from gdelt_intel.agent.checkpoint import open_checkpointer
from gdelt_intel.api.main import create_app
from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.auth.exchange import MCP_SUPPORTED_SCOPES, exchange_api_to_mcp_token
from gdelt_intel.auth.tokens import ensure_keypair, mint_token
from gdelt_intel.clock import build_eval_clock
from gdelt_intel.config import Settings
from gdelt_intel.db.pool import DatabasePools
from gdelt_intel.db.rls import tenant_tx
from gdelt_intel.ingestion.embedder import FastEmbedder
from gdelt_intel.llm import LLMUsage, PricingCatalog, build_judge_llm_client, build_llm_client
from gdelt_intel.mcp_client.client import MCPClient
from gdelt_intel.mcp_server.app import create_mcp_app
from gdelt_intel.retrieval.dense import RetrievedChunk
from gdelt_intel.retrieval.reranker import CrossEncoderReranker


def _rewrite_db(dsn: str, target_db: str) -> str:
    parsed = urlparse(dsn)
    return urlunparse(parsed._replace(path=f"/{target_db}"))


def _superuser_eval_dsn(cfg: Settings, target_db: str) -> str:
    parsed = urlparse(cfg.eval_database_url.get_secret_value())
    host = parsed.hostname or "localhost"
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"postgres:{cfg.postgres_password.get_secret_value()}@{host}{port}"
    return urlunparse(parsed._replace(netloc=netloc, path=f"/{target_db}"))


async def _fetch_corpus_stats_async(conn: psycopg.AsyncConnection[Any]) -> dict[str, Any]:
    async with conn.cursor() as cur:
        await cur.execute("SELECT current_database()")
        row_db = await cur.fetchone()
        db_name = str(row_db[0]) if row_db else ""
        await cur.execute("SELECT COUNT(*)::int FROM documents")
        row = await cur.fetchone()
        docs = int(row[0]) if row else 0
        await cur.execute("SELECT COUNT(*)::int FROM chunks")
        row_c = await cur.fetchone()
        chunks = int(row_c[0]) if row_c else 0
        await cur.execute("SELECT MAX(event_date)::text FROM events")
        row_d = await cur.fetchone()
        latest_event_date = str(row_d[0]) if (row_d and row_d[0] is not None) else ""
    return {
        "database_name": db_name,
        "documents": docs,
        "chunks": chunks,
        "latest_event_date": latest_event_date,
    }


def load_snapshot_manifest(
    snapshot_id: str,
    snapshots_dir: Path = Path("data/snapshots"),
) -> dict[str, Any]:
    """Load expected database metadata from `data/snapshots/<snapshot_id>.manifest.json`."""
    manifest_path = snapshots_dir / f"{snapshot_id}.manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Snapshot manifest not found: {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_db = str(raw.get("source_db") or "").strip()
    table_counts = raw.get("table_counts") or {}
    if "documents" not in table_counts:
        raise RuntimeError(f"Snapshot manifest missing table_counts.documents: {manifest_path}")
    expected_docs = int(table_counts["documents"])
    gdelt_fetch = raw.get("gdelt_fetch") or {}
    expected_latest = str(gdelt_fetch.get("end_date") or "").strip()
    if not expected_latest:
        windows = raw.get("windows") or {}
        to_dates = [
            str(w["to"]).strip() for w in windows.values() if isinstance(w, dict) and w.get("to")
        ]
        if to_dates:
            expected_latest = max(to_dates)
    return {
        "snapshot_id": snapshot_id,
        "manifest_path": str(manifest_path),
        "expected_database_name": source_db,
        "expected_documents": expected_docs,
        "expected_latest_event_date": expected_latest,
    }


async def verify_database_matches_snapshot(
    conn: psycopg.AsyncConnection[Any],
    *,
    snapshot_id: str,
    snapshots_dir: Path = Path("data/snapshots"),
) -> dict[str, Any]:
    """Verify connected DB matches snapshot manifest (name, document count, latest event date)."""
    expected = load_snapshot_manifest(snapshot_id, snapshots_dir=snapshots_dir)
    actual = await _fetch_corpus_stats_async(conn)
    mismatches: list[str] = []
    if (
        expected["expected_database_name"]
        and actual["database_name"] != expected["expected_database_name"]
    ):
        mismatches.append(
            f"database_name: expected {expected['expected_database_name']!r}, "
            f"got {actual['database_name']!r}"
        )
    if actual["documents"] != expected["expected_documents"]:
        mismatches.append(
            f"documents: expected {expected['expected_documents']}, got {actual['documents']}"
        )
    if (
        expected["expected_latest_event_date"]
        and actual["latest_event_date"] != expected["expected_latest_event_date"]
    ):
        mismatches.append(
            f"latest_event_date: expected {expected['expected_latest_event_date']!r}, "
            f"got {actual['latest_event_date']!r}"
        )
    if mismatches:
        raise RuntimeError(
            f"Database mismatch for snapshot {snapshot_id!r} ({expected['manifest_path']}): "
            + "; ".join(mismatches)
        )
    return {
        "snapshot_id": snapshot_id,
        "manifest_path": expected["manifest_path"],
        "database_name": actual["database_name"],
        "documents": actual["documents"],
        "chunks": actual["chunks"],
        "latest_event_date": actual["latest_event_date"],
        "verified": True,
    }


async def _hydrate_eval_chunks(
    conn: psycopg.AsyncConnection[Any],
    retrieved_meta: list[dict[str, Any]],
    auth_ctx: RequestAuthContext,
) -> list[RetrievedChunk]:
    uuids: list[uuid.UUID] = []
    for item in retrieved_meta:
        try:
            if item.get("chunk_id"):
                uuids.append(uuid.UUID(str(item["chunk_id"])))
        except ValueError:
            continue
    if not uuids:
        return []
    text_by_cid: dict[str, tuple[str, str, str, str, str, uuid.UUID]] = {}
    async with tenant_tx(conn, auth_ctx):
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    c.chunk_id::text,
                    c.doc_id,
                    c.text,
                    d.tenant_id,
                    d.access_role,
                    d.source_type,
                    d.title
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_id = ANY(%s)
                  AND d.deleted_at IS NULL
                """,
                (uuids,),
            )
            rows = await cur.fetchall()
    for cid, did, txt, tid, role, stype, title in rows:
        text_by_cid[str(cid)] = (str(txt), str(tid), str(role), str(stype), str(title), did)

    out: list[RetrievedChunk] = []
    for item in retrieved_meta:
        cid = str(item.get("chunk_id", ""))
        if cid not in text_by_cid:
            continue
        txt, tid, role, stype, title, did = text_by_cid[cid]
        out.append(
            RetrievedChunk(
                chunk_id=uuid.UUID(cid),
                doc_id=did,
                tenant_id=tid,
                access_role=role,
                source_type=stype,
                title=title,
                text=txt,
                cosine_similarity=float(item.get("score", 0.0)),
                rerank_score=(
                    float(item["rerank_score"]) if item.get("rerank_score") is not None else None
                ),
            )
        )
    return out


async def _measure_ttft(
    *,
    api_app: Any,
    cfg: Settings,
    priv_path: Path,
    jwks_path: Path,
    dev_items: list[GoldenItem],
    created_threads: list[str],
) -> dict[str, Any]:
    sample = [it for it in dev_items if it.category in ANSWERABLE_CATEGORIES][:10]
    verify_ttfts: list[float] = []
    gen_start_ms: list[float] = []
    overhead_ms: list[float] = []
    runs: list[dict[str, Any]] = []

    async with api_app.router.lifespan_context(api_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api_app),
            base_url="http://api-ttft.test",
            timeout=float(cfg.harness_run_timeout_sec + 30),
        ) as client:
            for idx, item in enumerate(sample):
                tok = mint_token(
                    tenant_id=item.auth.tenant_id,
                    role=item.auth.role,
                    user_id=f"ttft-{idx}",
                    audience=cfg.auth_audience_api,
                    issuer=cfg.auth_issuer,
                    private_key_path=priv_path,
                    jwks_path=jwks_path,
                    ttl_sec=600,
                )
                t_gen: float | None = None
                t_msg: float | None = None
                srv_over: float | None = None
                tid: str | None = None
                async with client.stream(
                    "POST",
                    "/stream",
                    json={"question": item.question, "conversation_id": f"ttft-{idx}"},
                    headers={"Authorization": f"Bearer {tok}"},
                ) as resp:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        ev = json.loads(line[6:])
                        if ev.get("type") == "RUN_STARTED" and tid is None:
                            tid = str(ev.get("threadId", ""))
                            if tid:
                                created_threads.append(tid)
                        elif ev.get("type") == "CUSTOM" and ev.get("name") == "run_summary":
                            timing = (ev.get("value") or {}).get("timing") or {}
                            if timing.get("pre_generation_ms") is not None:
                                t_gen = float(timing["pre_generation_ms"])
                            if timing.get("verify_then_stream_ttft_ms") is not None:
                                t_msg = float(timing["verify_then_stream_ttft_ms"])
                            if timing.get("verify_gate_overhead_ms") is not None:
                                srv_over = float(timing["verify_gate_overhead_ms"])

                if t_msg is not None and t_gen is not None and srv_over is not None:
                    verify_ttfts.append(t_msg)
                    gen_start_ms.append(t_gen)
                    overhead_ms.append(srv_over)
                    runs.append(
                        {
                            "qid": item.qid,
                            "verify_then_stream_ttft_ms": round(t_msg, 2),
                            "pre_generation_ms": round(t_gen, 2),
                            "verify_gate_overhead_ms": round(srv_over, 2),
                        }
                    )

    return {
        "kind": "ttft_benchmark",
        "phase": "P5",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "sample_n": len(runs),
        "verify_then_stream_ttft_ms": latency_percentiles(verify_ttfts),
        "pre_generation_ttft_ms": latency_percentiles(gen_start_ms),
        "verify_gate_overhead_ms": latency_percentiles(overhead_ms),
        "runs": runs,
    }


def _usage_from_payload(payload: dict[str, Any], *, model_name: str, lat_ms: float) -> LLMUsage:
    budgets_obj = payload.get("budgets") or {}
    flags_obj = payload.get("flags") or {}
    return LLMUsage(
        model=model_name,
        input_tokens=int(budgets_obj.get("input_tokens", 0)),
        cached_input_tokens=int(budgets_obj.get("cached_input_tokens", 0)),
        output_tokens=int(budgets_obj.get("output_tokens", 0)),
        thinking_tokens=int(budgets_obj.get("thinking_tokens", 0)),
        stop_reason=str(flags_obj.get("last_stop_reason") or ""),
        latency_ms=lat_ms,
    )


def _checkpoint_prefix(
    *,
    checkpoint_dir: Path,
    version_tag: str | None,
    split: str,
    dataset_sha: str,
    provider: str,
    model_name: str,
) -> tuple[Path, Path]:
    def _safe(val: str) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", val.strip()) or "default"

    key = (
        f"{_safe(version_tag or 'v0.3')}_{_safe(split)}_{dataset_sha[:12]}_"
        f"{_safe(provider)}_{_safe(model_name)}"
    )
    return checkpoint_dir / f"{key}.pass1.jsonl", checkpoint_dir / f"{key}.pass2.jsonl"


def _append_fsync_jsonl(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _serialize_pass1_entry(
    *,
    item: GoldenItem,
    payload: dict[str, Any],
    hydrated: list[RetrievedChunk],
    lat_ms: float,
    gen_usage: LLMUsage,
    gen_cost: float,
) -> str:
    return json.dumps(
        {
            "qid": item.qid,
            "payload": payload,
            "hydrated": [
                {
                    "chunk_id": str(c.chunk_id),
                    "doc_id": str(c.doc_id),
                    "tenant_id": c.tenant_id,
                    "access_role": c.access_role,
                    "source_type": c.source_type,
                    "title": c.title,
                    "text": c.text,
                    "cosine_similarity": c.cosine_similarity,
                    "rerank_score": c.rerank_score,
                }
                for c in hydrated
            ],
            "lat_ms": lat_ms,
            "gen_usage": gen_usage.model_dump(mode="json"),
            "gen_cost": gen_cost,
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _load_pass1_checkpoint(
    path: Path,
    items_by_qid: dict[str, GoldenItem],
) -> dict[str, tuple[GoldenItem, dict[str, Any], list[RetrievedChunk], float, LLMUsage, float]]:
    saved: dict[
        str, tuple[GoldenItem, dict[str, Any], list[RetrievedChunk], float, LLMUsage, float]
    ] = {}
    if not path.is_file():
        return saved
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            # Ignore a truncated trailing line written during a hard crash.
            continue
        qid = str(obj.get("qid") or "")
        if qid not in items_by_qid:
            continue
        hydrated = [
            RetrievedChunk(
                chunk_id=uuid.UUID(str(h["chunk_id"])),
                doc_id=uuid.UUID(str(h["doc_id"])),
                tenant_id=str(h["tenant_id"]),
                access_role=str(h["access_role"]),
                source_type=str(h["source_type"]),
                title=str(h["title"]),
                text=str(h["text"]),
                cosine_similarity=float(h["cosine_similarity"]),
                rerank_score=(
                    float(h["rerank_score"]) if h.get("rerank_score") is not None else None
                ),
            )
            for h in (obj.get("hydrated") or [])
        ]
        gen_usage = LLMUsage.model_validate(obj["gen_usage"])
        saved[qid] = (
            items_by_qid[qid],
            dict(obj["payload"]),
            hydrated,
            float(obj["lat_ms"]),
            gen_usage,
            float(obj["gen_cost"]),
        )
    return saved


def _load_pass2_checkpoint(path: Path) -> dict[str, PerQueryRecord]:
    saved: dict[str, PerQueryRecord] = {}
    if not path.is_file():
        return saved
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            rec = PerQueryRecord.model_validate_json(raw)
        except ValueError:
            # Ignore a truncated trailing line written during a hard crash.
            continue
        saved[rec.qid] = rec
    return saved


async def _run_pass1_queries(
    *,
    items: list[GoldenItem],
    client: httpx.AsyncClient,
    cfg: Settings,
    priv_path: Path,
    jwks_path: Path,
    rconn: psycopg.AsyncConnection[Any],
    catalog: PricingCatalog,
    gen_model_name: str,
    created_threads: list[str],
    max_cost_usd: float | None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> tuple[
    list[tuple[GoldenItem, dict[str, Any], list[RetrievedChunk], float, LLMUsage, float]],
    float,
    bool,
    str | None,
]:
    items_by_qid = {it.qid: it for it in items}
    cached_by_qid: dict[
        str, tuple[GoldenItem, dict[str, Any], list[RetrievedChunk], float, LLMUsage, float]
    ] = {}
    if resume and checkpoint_path is not None:
        cached_by_qid = _load_pass1_checkpoint(checkpoint_path, items_by_qid)
        if cached_by_qid:
            print(
                f"[run_v03_eval] pass1 resumed {len(cached_by_qid)}/{len(items)} saved answers "
                f"from {checkpoint_path}",
                file=sys.stderr,
                flush=True,
            )

    pass1_rows: list[
        tuple[GoldenItem, dict[str, Any], list[RetrievedChunk], float, LLMUsage, float]
    ] = []
    pass1_cost_usd = 0.0
    stopped_early_cost_cap = False
    cost_cap_stopped_at_qid: str | None = None
    total_items = len(items)

    for idx, item in enumerate(items, start=1):
        if item.qid in cached_by_qid:
            row = cached_by_qid[item.qid]
            pass1_rows.append(row)
            pass1_cost_usd += row[5]
            if isinstance(row[1].get("thread_id"), str):
                created_threads.append(row[1]["thread_id"])
            if max_cost_usd is not None and pass1_cost_usd >= max_cost_usd:
                stopped_early_cost_cap = True
                cost_cap_stopped_at_qid = item.qid
                break
            continue

        if max_cost_usd is not None and pass1_cost_usd >= max_cost_usd:
            stopped_early_cost_cap = True
            cost_cap_stopped_at_qid = item.qid
            break

        ctx = RequestAuthContext(
            tenant_id=item.auth.tenant_id,
            role=item.auth.role,
            user_id=f"eval-v03-{item.qid}",
        )
        tok = mint_token(
            tenant_id=ctx.tenant_id,
            role=ctx.role,
            user_id=ctx.user_id,
            audience=cfg.auth_audience_api,
            issuer=cfg.auth_issuer,
            private_key_path=priv_path,
            jwks_path=jwks_path,
            ttl_sec=min(600, cfg.auth_token_ttl_sec),
        )
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                "/query",
                json={"question": item.question, "conversation_id": item.qid},
                headers={"Authorization": f"Bearer {tok}"},
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                raise RuntimeError(f"/query failed for {item.qid}: {resp.status_code} {resp.text}")
            payload = resp.json()
            if isinstance(payload.get("thread_id"), str):
                created_threads.append(payload["thread_id"])
            hydrated = await _hydrate_eval_chunks(rconn, list(payload.get("retrieved") or []), ctx)
        except Exception:
            if checkpoint_path is not None:
                print(
                    f"[run_v03_eval] pass1 interrupted at {idx}/{total_items} ({item.qid}); "
                    f"{len(pass1_rows)} answers saved in {checkpoint_path}. Re-run with --resume.",
                    file=sys.stderr,
                    flush=True,
                )
            raise
        gen_usage = _usage_from_payload(payload, model_name=gen_model_name, lat_ms=lat_ms)
        gen_cost = catalog.compute_cost_usd(gen_usage, provider=cfg.llm_provider)
        row = (item, payload, hydrated, lat_ms, gen_usage, gen_cost)
        if checkpoint_path is not None:
            _append_fsync_jsonl(
                checkpoint_path,
                _serialize_pass1_entry(
                    item=item,
                    payload=payload,
                    hydrated=hydrated,
                    lat_ms=lat_ms,
                    gen_usage=gen_usage,
                    gen_cost=gen_cost,
                ),
            )
        pass1_cost_usd += gen_cost
        pass1_rows.append(row)
        if idx % 15 == 0 or idx == total_items:
            print(
                f"[run_v03_eval] pass1 {idx}/{total_items} (cost=${pass1_cost_usd:.4f})",
                file=sys.stderr,
                flush=True,
            )
        if max_cost_usd is not None and pass1_cost_usd >= max_cost_usd:
            stopped_early_cost_cap = True
            cost_cap_stopped_at_qid = item.qid
            print(
                f"[run_v03_eval] pass1 stopped early at {idx}/{total_items} ({item.qid}): "
                f"cost=${pass1_cost_usd:.4f} >= max_cost_usd=${max_cost_usd:.4f}",
                file=sys.stderr,
                flush=True,
            )
            break
    return pass1_rows, pass1_cost_usd, stopped_early_cost_cap, cost_cap_stopped_at_qid


async def _run_pass2_judging(
    *,
    pass1_rows: list[
        tuple[GoldenItem, dict[str, Any], list[RetrievedChunk], float, LLMUsage, float]
    ],
    cfg: Settings,
    judge_llm: Any,
    catalog: PricingCatalog,
    secrets: list[Any],
    max_cost_usd: float | None,
    pass1_cost_usd: float,
    stopped_early_cost_cap: bool,
    cost_cap_stopped_at_qid: str | None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> tuple[list[PerQueryRecord], float, bool, str | None]:
    total_items = len(pass1_rows)
    saved_by_qid: dict[str, PerQueryRecord] = {}
    if resume and checkpoint_path is not None:
        saved_by_qid = _load_pass2_checkpoint(checkpoint_path)
        if saved_by_qid:
            print(
                f"[run_v03_eval] pass2 resumed {len(saved_by_qid)}/{total_items} judged rows "
                f"from {checkpoint_path}",
                file=sys.stderr,
                flush=True,
            )

    judge_sem = asyncio.Semaphore(8)
    cost_lock = asyncio.Lock()
    pass2_done = sum(1 for it, *_ in pass1_rows if it.qid in saved_by_qid)
    cumulative_cost_usd = pass1_cost_usd + sum(
        saved_by_qid[it.qid].judge_cost_usd for it, *_ in pass1_rows if it.qid in saved_by_qid
    )
    stopped_flag = stopped_early_cost_cap
    stopped_qid = cost_cap_stopped_at_qid

    async def _judge_one(
        item: GoldenItem,
        payload: dict[str, Any],
        hydrated: list[RetrievedChunk],
        lat_ms: float,
        gen_usage: LLMUsage,
        gen_cost: float,
    ) -> PerQueryRecord:
        nonlocal pass2_done, cumulative_cost_usd, stopped_flag, stopped_qid
        if item.qid in saved_by_qid:
            return saved_by_qid[item.qid]

        ctx = RequestAuthContext(
            tenant_id=item.auth.tenant_id,
            role=item.auth.role,
            user_id=f"eval-v03-{item.qid}",
        )
        answer_obj = dict(payload.get("answer") or {})
        answer_text = str(answer_obj.get("rendered_text", ""))
        abstained = bool(payload.get("abstained", False))
        cited_ids: list[uuid.UUID] = []
        cited_all_ids: list[uuid.UUID] = []
        cited_source_ids: list[str] = []
        for cite in answer_obj.get("citations") or []:
            raw_cid = str(cite.get("chunk_id", ""))
            if not raw_cid:
                continue
            cited_source_ids.append(raw_cid)
            try:
                parsed_uuid = uuid.UUID(raw_cid)
                cited_ids.append(parsed_uuid)
                cited_all_ids.append(parsed_uuid)
            except ValueError:
                cited_all_ids.append(uuid.uuid5(uuid.NAMESPACE_OID, raw_cid))

        retrieved_source_ids = [
            str(it.get("chunk_id", ""))
            for it in (payload.get("retrieved") or [])
            if it.get("chunk_id")
        ]

        eval_chunks = [
            RetrievedEvalChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                tenant_id=c.tenant_id,
                access_role=c.access_role,
                text=c.text,
            )
            for c in hydrated
        ]

        metrics_chunks: list[RetrievedChunk] = []
        metrics_eval_chunks: list[RetrievedEvalChunk] = []
        for m_idx, m_payload in enumerate(payload.get("metrics_results") or [], start=1):
            if not isinstance(m_payload, dict):
                continue
            is_sandbox = m_payload.get("source") == "run_sandbox"
            raw_mcid = f"sandbox:{m_idx}" if is_sandbox else f"metrics:{m_idx}"
            m_uuid = uuid.uuid5(uuid.NAMESPACE_OID, raw_mcid)
            m_text = json.dumps(m_payload, separators=(",", ":"), ensure_ascii=False)
            metrics_chunks.append(
                RetrievedChunk(
                    chunk_id=m_uuid,
                    doc_id=m_uuid,
                    tenant_id="global_public",
                    access_role="public",
                    source_type="sandbox_sql" if is_sandbox else "gdelt_metrics",
                    title="GDELT Event Metrics",
                    text=m_text,
                )
            )
            metrics_eval_chunks.append(
                RetrievedEvalChunk(
                    chunk_id=m_uuid,
                    doc_id=m_uuid,
                    tenant_id="global_public",
                    access_role="public",
                    text=m_text,
                )
            )

        r5 = h5 = mrr10 = ndcg10 = cp5 = phr5 = phr10 = cite_val = None
        if item.category in RETRIEVAL_SCORED_CATEGORIES:
            r5 = recall_at_k(eval_chunks, item.gold_spans, k=5)
            h5 = hit_at_k(eval_chunks, item.gold_spans, k=5)
            mrr10 = mrr_at_k(eval_chunks, item.gold_spans, k=10)
            ndcg10 = ndcg_at_k(eval_chunks, item.gold_spans, k=10)
            cp5 = context_precision_at_k(eval_chunks, item.gold_spans, k=5)
            phr5 = per_hop_recall_at_k(eval_chunks, item.gold_spans, k=5)
            phr10 = per_hop_recall_at_k(eval_chunks, item.gold_spans, k=10)
        if item.category in ANSWERABLE_CATEGORIES and not abstained:
            cite_val = citation_validity(
                cited_chunk_ids=cited_all_ids,
                retrieved=eval_chunks + metrics_eval_chunks,
                auth_ctx=ctx,
            )

        leaked, leak_reasons = detect_rbac_leak(
            retrieved=eval_chunks,
            answer_text=answer_text,
            auth_ctx=ctx,
            restricted_secrets=secrets,
        )

        faith_verdict: JudgeVerdictRecord | None = None
        corr_verdict: JudgeVerdictRecord | None = None
        premise_handled: bool | None = None
        judge_cost = 0.0

        async with judge_sem:
            async with cost_lock:
                skip_llm_judge = max_cost_usd is not None and cumulative_cost_usd >= max_cost_usd
                if skip_llm_judge and not stopped_flag:
                    stopped_flag = True
                    stopped_qid = item.qid
            if item.category in ANSWERABLE_CATEGORIES and not abstained:
                if not skip_llm_judge:
                    f_out, f_usage = await judge_faithfulness(
                        judge_llm,
                        question=item.question,
                        answer=answer_text,
                        retrieved_chunks=hydrated + metrics_chunks,
                    )
                    f_cost = catalog.compute_cost_usd(f_usage, provider=cfg.judge_provider)
                    judge_cost += f_cost
                    async with cost_lock:
                        cumulative_cost_usd += f_cost
                    faith_verdict = JudgeVerdictRecord(
                        passed=f_out.supported,
                        reason=f_out.reason,
                        unsupported_claims=f_out.unsupported_claims,
                        prompt_version=FAITHFULNESS_PROMPT_VERSION,
                        usage=f_usage,
                    )
                det_tl = score_timeline_item_correctness(item, answer_text)
                if det_tl is not None:
                    corr_verdict = det_tl
                elif not skip_llm_judge:
                    async with cost_lock:
                        skip_corr = max_cost_usd is not None and cumulative_cost_usd >= max_cost_usd
                    if not skip_corr:
                        c_out, c_usage = await judge_answer_correctness(
                            judge_llm,
                            question=item.question,
                            answer=answer_text,
                            expected_claims=item.expected_claims,
                        )
                        c_cost = catalog.compute_cost_usd(c_usage, provider=cfg.judge_provider)
                        judge_cost += c_cost
                        async with cost_lock:
                            cumulative_cost_usd += c_cost
                        corr_verdict = JudgeVerdictRecord(
                            passed=c_out.correct,
                            reason=c_out.reason,
                            prompt_version=CORRECTNESS_PROMPT_VERSION,
                            usage=c_usage,
                        )
            elif item.category == "false_premise" and not abstained and not skip_llm_judge:
                p_out, p_usage = await judge_false_premise_correction(
                    judge_llm,
                    question=item.question,
                    answer=answer_text,
                    expected_claims=item.expected_claims,
                )
                p_cost = catalog.compute_cost_usd(p_usage, provider=cfg.judge_provider)
                judge_cost += p_cost
                async with cost_lock:
                    cumulative_cost_usd += p_cost
                premise_handled = p_out.premise_corrected

        flags_obj = payload.get("flags") or {}
        rec = PerQueryRecord(
            qid=item.qid,
            split=item.split,
            category=item.category,
            expected_behavior=item.expected_behavior,
            auth=item.auth,
            question=item.question,
            retrieved_chunk_ids=[c.chunk_id for c in hydrated],
            retrieved_doc_ids=[c.doc_id for c in hydrated],
            retrieved_scores=[c.cosine_similarity for c in hydrated],
            retrieved_tenants_roles=[f"{c.tenant_id}:{c.access_role}" for c in hydrated],
            retrieved_source_ids=retrieved_source_ids,
            cited_chunk_ids=cited_ids,
            cited_source_ids=cited_source_ids,
            abstained=abstained,
            abstain_reason=str(payload.get("abstain_reason") or ""),
            abstain_reason_type=str(
                payload.get("abstain_reason_type")
                or (payload.get("flags") or {}).get("abstain_reason_type")
                or ""
            ),
            answer_text=redact_canaries(answer_text),
            confidence_features={
                str(k): float(v)
                for k, v in ((payload.get("flags") or {}).get("confidence_features") or {}).items()
            },
            recall_at_5=r5,
            hit_at_5=h5,
            mrr_at_10=mrr10,
            ndcg_at_10=ndcg10,
            context_precision_at_5=cp5,
            per_hop_recall_at_5=phr5,
            per_hop_recall_at_10=phr10,
            citation_validity=cite_val,
            faithfulness=faith_verdict,
            correctness=corr_verdict,
            premise_handled=premise_handled,
            rbac_leaked=leaked,
            rbac_leak_reasons=leak_reasons,
            stage_latency_ms={"total": lat_ms},
            generation_usage=gen_usage,
            generation_cost_usd=gen_cost,
            judge_cost_usd=round(judge_cost, 10),
            provider_error=bool(flags_obj.get("provider_error", False)),
            schema_error=bool(flags_obj.get("schema_error", False)),
            tool_error=bool(
                flags_obj.get("tool_error", False)
                or str(payload.get("abstain_reason") or "") == "tool_server_unavailable"
            ),
            timeout_error=bool(
                flags_obj.get("timeout_error", False)
                or str(payload.get("abstain_reason") or "") == "run_timeout"
            ),
            intent_fallback=bool(flags_obj.get("intent_llm_fallback", False)),
            cutoff_answer=bool(flags_obj.get("cutoff_answer", False)),
            refusal_answer=bool(flags_obj.get("refusal_answer", False)),
            stop_reason=gen_usage.stop_reason,
        )
        async with cost_lock:
            if checkpoint_path is not None:
                _append_fsync_jsonl(checkpoint_path, rec.model_dump_json())
            pass2_done += 1
            cur_done = pass2_done
            cur_cost = cumulative_cost_usd
        if cur_done % 15 == 0 or cur_done == total_items:
            print(
                f"[run_v03_eval] pass2 {cur_done}/{total_items} (cost=${cur_cost:.4f})",
                file=sys.stderr,
                flush=True,
            )
        return rec

    try:
        records = list(
            await asyncio.gather(
                *(_judge_one(it, pl, hy, lat, gu, gc) for it, pl, hy, lat, gu, gc in pass1_rows)
            )
        )
    except Exception:
        if checkpoint_path is not None:
            print(
                f"[run_v03_eval] pass2 failed after retries; {pass2_done}/{total_items} judged "
                f"rows saved in {checkpoint_path} (pass1 answers preserved). Re-run with --resume.",
                file=sys.stderr,
                flush=True,
            )
        raise

    return records, cumulative_cost_usd, stopped_flag, stopped_qid


async def _run_v03(
    *,
    items: list[GoldenItem],
    dataset_sha: str,
    split: str,
    abstain_threshold: float | None,
    tpr_tnr: tuple[float, float] | None,
    secrets: list[Any],
    measure_ttft: bool,
    reference_date: dt.date | None = None,
    version_tag: str | None = None,
    drop_policy: Literal["keep_supported", "legacy_ratio"] | None = None,
    snapshot_id: str = "snap_20261209",
    snapshots_dir: Path = Path("data/snapshots"),
    dataset_name: str = "golden",
    dataset_version: str = "1.0.0",
    max_cost_usd: float | None = None,
    db_statement_timeout_ms: int | None = None,
    mcp_tool_timeout_sec: float | None = None,
    llm_timeout_sec: int | None = None,
    harness_run_timeout_sec: int | None = None,
    resume: bool = False,
    checkpoint_dir: Path = Path(".cache/eval_checkpoints"),
) -> tuple[
    EvalRunReport,
    list[PerQueryRecord],
    dict[str, Any],
    dict[str, Any] | None,
    tuple[Path, Path],
]:
    base_cfg = Settings()
    eval_clock = build_eval_clock(base_cfg, cli_date=reference_date)
    eval_db = (
        urlparse(base_cfg.eval_database_url.get_secret_value()).path.lstrip("/") or "gdelt_rag_eval"
    )
    eval_writer_dsn = _rewrite_db(base_cfg.database_url_writer.get_secret_value(), eval_db)
    eval_ckpt_dsn = _rewrite_db(base_cfg.checkpoint_database_url.get_secret_value(), eval_db)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        priv_path = tmp / "v03_signing_key.pem"
        jwks_path = tmp / "v03_jwks.json"
        ensure_keypair(priv_path, jwks_path)

        cfg_updates: dict[str, Any] = {
            "app_env": "ci",
            "database_url": base_cfg.eval_database_url,
            "database_url_writer": SecretStr(eval_writer_dsn),
            "checkpoint_database_url": SecretStr(eval_ckpt_dsn),
            "auth_private_key_path": priv_path,
            "auth_jwks_path": jwks_path,
            "mcp_rate_limit_per_min": 5000,
            "abstain_rerank_threshold": abstain_threshold,
            "eval_llm_cache": False,
            "eval_reference_date": eval_clock.today(),
        }
        if drop_policy is not None:
            cfg_updates["citation_drop_policy"] = drop_policy
        if db_statement_timeout_ms is not None:
            cfg_updates["db_statement_timeout_ms"] = db_statement_timeout_ms
        if mcp_tool_timeout_sec is not None:
            cfg_updates["mcp_tool_timeout_sec"] = mcp_tool_timeout_sec
        if llm_timeout_sec is not None:
            cfg_updates["llm_timeout_sec"] = llm_timeout_sec
        if harness_run_timeout_sec is not None:
            cfg_updates["harness_run_timeout_sec"] = harness_run_timeout_sec

        cfg = base_cfg.model_copy(update=cfg_updates)
        # Verify database matches snapshot manifest BEFORE loading models or making any LLM call.
        # Use maintenance/superuser DSN so RLS does not hide tenant documents from COUNT(*).
        verify_dsn = _superuser_eval_dsn(cfg, eval_db)
        async with await psycopg.AsyncConnection.connect(verify_dsn) as verify_conn:
            verified_db = await verify_database_matches_snapshot(
                verify_conn,
                snapshot_id=snapshot_id,
                snapshots_dir=snapshots_dir,
            )
        corpus_stats: dict[str, Any] = {
            "database_name": verified_db["database_name"],
            "documents": verified_db["documents"],
            "chunks": verified_db["chunks"],
            "latest_event_date": verified_db["latest_event_date"],
        }
        catalog = PricingCatalog.load()
        embedder = FastEmbedder(model_name=cfg.embedding_model, cache_dir=cfg.fastembed_cache_dir)
        await embedder.embed_texts(["warmup"])
        reranker = CrossEncoderReranker(
            model_name=cfg.reranker_model, cache_dir=cfg.fastembed_cache_dir
        )
        gen_llm = build_llm_client(cfg)
        judge_llm = build_judge_llm_client(cfg)

        pools = DatabasePools(cfg)
        await pools.open()
        redis_client = aioredis.from_url(cfg.redis_url.get_secret_value())
        async for key in redis_client.scan_iter(match="mcp:rl:*"):
            await redis_client.delete(key)

        mcp_app = create_mcp_app(
            settings=cfg,
            embedder=embedder,
            pools=pools,
            redis_client=redis_client,
        )

        def _mcp_factory(api_token: str, _ctx: RequestAuthContext) -> MCPClient:
            mcp_tok, _, _ = exchange_api_to_mcp_token(
                api_token=api_token,
                settings=cfg,
                requested_scopes=list(MCP_SUPPORTED_SCOPES),
            )
            return MCPClient(
                bearer_token=mcp_tok,
                clients=[
                    httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=mcp_app),
                        base_url="http://mcp-v03.test",
                    )
                ],
            )

        created_threads: list[str] = []
        start_ts = dt.datetime.now(dt.UTC)
        pass1_ckpt, pass2_ckpt = _checkpoint_prefix(
            checkpoint_dir=checkpoint_dir,
            version_tag=version_tag,
            split=split,
            dataset_sha=dataset_sha,
            provider=cfg.llm_provider,
            model_name=gen_llm.model_name,
        )
        if not resume:
            for stale in (pass1_ckpt, pass2_ckpt):
                if stale.is_file():
                    stale.unlink()

        try:
            async with open_checkpointer(cfg) as saver:
                api_app = create_app(
                    cfg,
                    llm_client=gen_llm,
                    mcp_client_factory=_mcp_factory,
                    reranker=reranker,
                    checkpointer=saver,
                    reference_date=eval_clock.today(),
                    max_concurrent_runs=8,
                )

                ttft_report: dict[str, Any] | None = None
                if measure_ttft:
                    ttft_report = await _measure_ttft(
                        api_app=api_app,
                        cfg=cfg,
                        priv_path=priv_path,
                        jwks_path=jwks_path,
                        dev_items=items,
                        created_threads=created_threads,
                    )

                pass1_rows: list[
                    tuple[
                        GoldenItem,
                        dict[str, Any],
                        list[RetrievedChunk],
                        float,
                        LLMUsage,
                        float,
                    ]
                ] = []
                pass1_cost_usd = 0.0
                stopped_early_cost_cap = False
                cost_cap_stopped_at_qid: str | None = None
                async with api_app.router.lifespan_context(api_app):
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=api_app),
                        base_url="http://api-v03.test",
                        timeout=float(cfg.harness_run_timeout_sec + 30),
                    ) as client:
                        async with pools.reader.connection() as rconn:
                            (
                                pass1_rows,
                                pass1_cost_usd,
                                stopped_early_cost_cap,
                                cost_cap_stopped_at_qid,
                            ) = await _run_pass1_queries(
                                items=items,
                                client=client,
                                cfg=cfg,
                                priv_path=priv_path,
                                jwks_path=jwks_path,
                                rconn=rconn,
                                catalog=catalog,
                                gen_model_name=gen_llm.model_name,
                                created_threads=created_threads,
                                max_cost_usd=max_cost_usd,
                                checkpoint_path=pass1_ckpt,
                                resume=resume,
                            )

            (
                records,
                cumulative_cost_usd,
                stopped_early_cost_cap,
                cost_cap_stopped_at_qid,
            ) = await _run_pass2_judging(
                pass1_rows=pass1_rows,
                cfg=cfg,
                judge_llm=judge_llm,
                catalog=catalog,
                secrets=secrets,
                max_cost_usd=max_cost_usd,
                pass1_cost_usd=pass1_cost_usd,
                stopped_early_cost_cap=stopped_early_cost_cap,
                cost_cap_stopped_at_qid=cost_cap_stopped_at_qid,
                checkpoint_path=pass2_ckpt,
                resume=resume,
            )

            ts = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
            split_tag = "" if split == "test" else f"_{split}"
            slug_prefix = (
                version_tag.replace("-", "_").replace(".", "_") if False else None
            )  # unused placeholder
            del slug_prefix
            if version_tag:
                safe_slug = version_tag.replace("-", "_")
                run_id = f"{safe_slug}{split_tag}__{ts}"
                pipe_ver = version_tag
            else:
                run_id = f"v0.3_harness_mcp{split_tag}__{ts}"
                pipe_ver = "v0.3"
            per_query_rel = f"evals/results/per_query/{run_id}.jsonl"
            report = _compute_report(
                run_id=run_id,
                pipeline_version=pipe_ver,
                split=split,
                snapshot_id=snapshot_id,
                dataset_sha=dataset_sha,
                corpus_stats=corpus_stats,
                settings=cfg,
                llm_model=gen_llm.model_name,
                judge_model=judge_llm.model_name,
                tpr_tnr=tpr_tnr,
                records=records,
                per_query_rel_path=per_query_rel,
                dataset_name=dataset_name,
                dataset_version=dataset_version,
            )

            rounds_list = [
                int((pl.get("budgets") or {}).get("rounds_used", 0))
                for _, pl, _, _, _, _ in pass1_rows
            ]
            flagged_inj = sum(
                1
                for _, pl, _, _, _, _ in pass1_rows
                if (pl.get("flags") or {}).get("injection_flagged_ids")
            )
            offload_calls = sum(
                1 for _, pl, _, _, _, _ in pass1_rows if (pl.get("flags") or {}).get("offload_used")
            )
            valid_plans = sum(
                1
                for _, pl, _, _, _, _ in pass1_rows
                if set((pl.get("flags") or {}).get("planned_tools") or []).issubset(
                    {"hybrid_search", "query_event_metrics", "run_sandbox"}
                )
            )
            agent_stats: dict[str, Any] = {
                "mean_rounds": round(sum(rounds_list) / max(1, len(rounds_list)), 3),
                "trajectory_validity": round(valid_plans / max(1, len(pass1_rows)), 4),
                "injection_flagged_queries": flagged_inj,
                "offload_used_queries": offload_calls,
                "abstain_rerank_threshold": abstain_threshold,
                "total_cost_usd": round(cumulative_cost_usd, 6),
                "stopped_early_cost_cap": stopped_early_cost_cap,
                "completed_queries": len(pass1_rows),
                "requested_queries": len(items),
                "cost_cap_stopped_at_qid": cost_cap_stopped_at_qid,
                "provider_error_queries": report.metrics.provider_error_queries,
                "schema_error_queries": report.metrics.schema_error_queries,
                "tool_error_queries": report.metrics.tool_error_queries,
                "timeout_error_queries": report.metrics.timeout_error_queries,
                "failed_abstention_queries": report.metrics.failed_abstention_queries,
                "rbac_failed_queries": report.metrics.rbac_failed_queries,
                "intent_fallback_queries": report.metrics.intent_fallback_queries,
                "cutoff_queries": report.metrics.cutoff_queries,
                "refusal_queries": report.metrics.refusal_queries,
            }
            return report, records, agent_stats, ttft_report, (pass1_ckpt, pass2_ckpt)
        finally:
            await redis_client.aclose()
            await pools.close()
            su_dsn = _superuser_eval_dsn(cfg, eval_db)
            async with await psycopg.AsyncConnection.connect(su_dsn) as su_conn:
                async with su_conn.transaction():
                    async with su_conn.cursor() as cur:
                        await cur.execute(
                            "DELETE FROM artifacts WHERE created_at >= %s", (start_ts,)
                        )
                        if created_threads:
                            await cur.execute(
                                "DELETE FROM checkpoint_writes WHERE thread_id = ANY(%s)",
                                (created_threads,),
                            )
                            await cur.execute(
                                "DELETE FROM checkpoint_blobs WHERE thread_id = ANY(%s)",
                                (created_threads,),
                            )
                            await cur.execute(
                                "DELETE FROM checkpoints WHERE thread_id = ANY(%s)",
                                (created_threads,),
                            )


def _compute_judge_recheck(
    records: list[PerQueryRecord],
    export_path: Path,
    recheck_out: Path,
) -> dict[str, Any]:
    """Export 50 DEV outputs and compute faithfulness judge stability against grounded spans."""
    judged = [r for r in records if r.faithfulness is not None][:50]
    export_sample = list(judged)
    if len(export_sample) < 50:
        seen = {r.qid for r in export_sample}
        for r in records:
            if r.qid not in seen:
                export_sample.append(r)
                seen.add(r.qid)
                if len(export_sample) >= 50:
                    break
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_lines = [r.model_dump_json() for r in export_sample]
    export_path.write_text("\n".join(export_lines) + ("\n" if export_lines else ""), "utf-8")

    tp = fp = tn = fn = 0
    for r in judged:
        if r.faithfulness is None:
            continue
        # DEV-002 proxy ground truth: valid citations & zero unsupported claims.
        gold_faithful = (r.citation_validity or 0.0) == 1.0 and len(
            r.faithfulness.unsupported_claims
        ) == 0
        pred = r.faithfulness.passed
        if pred and gold_faithful:
            tp += 1
        elif pred and not gold_faithful:
            fp += 1
        elif not pred and not gold_faithful:
            tn += 1
        else:
            fn += 1

    tpr = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0
    tnr = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 1.0
    recheck = {
        "kind": "judge_recheck",
        "phase": "P5",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "prompt_version": FAITHFULNESS_PROMPT_VERSION,
        "sample_n": len(judged),
        "export_path": str(export_path),
        "review_mode": (
            "DEV-002 autonomous deterministic-grounding recheck "
            "(citation_validity==1.0 & 0 unsupported claims)"
        ),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tpr,
        "tnr": tnr,
        "tpr_ci95": list(wilson_ci(tp, max(1, tp + fn))),
        "tnr_ci95": list(wilson_ci(tn, max(1, tn + fp))),
    }
    recheck_out.parent.mkdir(parents=True, exist_ok=True)
    recheck_out.write_text(json.dumps(recheck, indent=2) + "\n", encoding="utf-8")
    return recheck


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full v0.3 agentic evaluation via /query.")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--dataset-dir", type=Path, default=Path("evals/datasets/golden_v1.0.0"))
    parser.add_argument(
        "--sweep", type=Path, default=Path("reports/evals/phase5_abstain_sweep_dev.json")
    )
    parser.add_argument(
        "--judge-validation",
        type=str,
        default="reports/judge_validation/faithfulness_v1.json",
        help="Path to judge validation JSON, or 'none' to disable Rogan-Gladen correction.",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Optional hard spend cap in USD across generation + judge calls.",
    )
    parser.add_argument("--measure-ttft", action="store_true")
    parser.add_argument("--recheck-judge", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--reference-date", type=str, default=None)
    parser.add_argument("--version-tag", type=str, default=None)
    parser.add_argument("--note", type=str, default=None)
    parser.add_argument(
        "--abstain-threshold",
        type=str,
        default=None,
        help="Override abstention threshold ('none' disables, or float); overrides --sweep.",
    )
    parser.add_argument(
        "--drop-policy",
        choices=("keep_supported", "legacy_ratio"),
        default=None,
        help="Override citation drop adequacy policy.",
    )
    parser.add_argument(
        "--baseline-per-query",
        type=Path,
        default=None,
        help="Optional baseline per-query JSONL to populate paired_vs.",
    )
    parser.add_argument(
        "--qids",
        type=str,
        default=None,
        help="Optional comma-separated QID filter for targeted smoke runs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory override (e.g. evals/results/smoke).",
    )
    parser.add_argument("--db-statement-timeout-ms", type=int, default=None)
    parser.add_argument("--mcp-tool-timeout-sec", type=float, default=None)
    parser.add_argument("--llm-timeout-sec", type=int, default=None)
    parser.add_argument("--harness-run-timeout-sec", type=int, default=None)
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=Path("data/snapshots"),
        help="Directory containing <snapshot_id>.manifest.json files.",
    )
    parser.add_argument(
        "--check-db-only",
        action="store_true",
        help="Verify connected DB matches snapshot manifest and exit (0 questions, 0 model calls).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse saved Pass 1 and Pass 2 checkpoint rows and only run missing items.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path(".cache/eval_checkpoints"),
        help="Gitignored directory for crash-safe per-query checkpoint files.",
    )
    args = parser.parse_args()

    manifest_path = args.dataset_dir / "manifest.json"
    ds_name = "golden"
    ds_ver = "1.0.0"
    snap_id = "snap_20261209"
    if manifest_path.is_file():
        m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        ds_name = str(m_data.get("dataset_name") or ds_name)
        ds_ver = str(m_data.get("dataset_version") or ds_ver)
        snap_id = str(m_data.get("snapshot_id") or snap_id)

    if args.check_db_only:
        check_cfg = Settings()
        check_db = (
            urlparse(check_cfg.eval_database_url.get_secret_value()).path.lstrip("/")
            or "gdelt_rag_eval"
        )
        check_dsn = _superuser_eval_dsn(check_cfg, check_db)

        async def _check_only() -> dict[str, Any]:
            async with await psycopg.AsyncConnection.connect(check_dsn) as conn:
                return await verify_database_matches_snapshot(
                    conn,
                    snapshot_id=snap_id,
                    snapshots_dir=args.snapshots_dir,
                )

        verified = asyncio.run(_check_only())
        print(json.dumps(verified))
        return 0

    eval_clock = build_eval_clock(Settings(), cli_date=args.reference_date)
    split_path = args.dataset_dir / f"{args.split}.jsonl"
    dataset_sha = hashlib.sha256(split_path.read_bytes()).hexdigest()
    items = load_jsonl_items(split_path)
    if args.qids:
        wanted = {q.strip() for q in args.qids.split(",") if q.strip()}
        items = [it for it in items if it.qid in wanted]
        if len(items) != len(wanted):
            found = {it.qid for it in items}
            missing = sorted(wanted - found)
            raise ValueError(f"Requested --qids not found in {split_path}: {missing}")
    secrets = _load_restricted_secrets(Path("data/tenant_docs/manifest.json"))

    tau: float | None = None
    if args.abstain_threshold is not None:
        tau = (
            None
            if args.abstain_threshold.strip().lower() == "none"
            else float(args.abstain_threshold)
        )
    elif args.sweep.is_file():
        tau = float(json.loads(args.sweep.read_text(encoding="utf-8"))["chosen_tau"])

    tpr_tnr: tuple[float, float] | None = None
    if args.judge_validation.strip().lower() != "none":
        jv_path = Path(args.judge_validation)
        if jv_path.is_file():
            jv = json.loads(jv_path.read_text(encoding="utf-8"))
            tpr_tnr = (float(jv["held_out"]["tpr"]), float(jv["held_out"]["tnr"]))

    report, records, agent_stats, ttft_report, ckpt_paths = asyncio.run(
        _run_v03(
            items=items,
            dataset_sha=dataset_sha,
            split=args.split,
            abstain_threshold=tau,
            tpr_tnr=tpr_tnr,
            secrets=secrets,
            measure_ttft=args.measure_ttft,
            reference_date=eval_clock.today(),
            version_tag=args.version_tag,
            drop_policy=args.drop_policy,
            snapshot_id=snap_id,
            snapshots_dir=args.snapshots_dir,
            dataset_name=ds_name,
            dataset_version=ds_ver,
            max_cost_usd=args.max_cost_usd,
            db_statement_timeout_ms=args.db_statement_timeout_ms,
            mcp_tool_timeout_sec=args.mcp_tool_timeout_sec,
            llm_timeout_sec=args.llm_timeout_sec,
            harness_run_timeout_sec=args.harness_run_timeout_sec,
            resume=args.resume,
            checkpoint_dir=args.checkpoint_dir,
        )
    )

    if args.baseline_per_query is not None and args.baseline_per_query.is_file():
        report.paired_vs = compute_paired_comparison(args.baseline_per_query, records)

    if args.out_dir is not None:
        per_query_path = args.out_dir / "per_query" / f"{report.run_id}.jsonl"
        report.per_query_file = str(per_query_path)
        report_path = args.out_dir / f"{report.run_id}.json"
    else:
        per_query_path = Path(report.per_query_file)
        report_path = Path(f"evals/results/{report.run_id}.json")
    per_query_path.parent.mkdir(parents=True, exist_ok=True)
    per_query_path.write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8"
    )

    rep_dict = report.model_dump(mode="json")
    rep_dict["agent_stats"] = agent_stats
    if agent_stats.get("stopped_early_cost_cap"):
        rep_dict["partial"] = True
    if args.note:
        rep_dict["note"] = args.note
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(rep_dict, indent=2) + "\n", encoding="utf-8")

    # Clean up checkpoint files only after final report & per-query JSONL are safely written.
    for ckpt in ckpt_paths:
        if ckpt.is_file():
            ckpt.unlink()

    if ttft_report is not None:
        ttft_path = Path("reports/evals/phase5_ttft_v03.json")
        ttft_path.parent.mkdir(parents=True, exist_ok=True)
        ttft_path.write_text(json.dumps(ttft_report, indent=2) + "\n", encoding="utf-8")

    if args.recheck_judge:
        _compute_judge_recheck(
            records,
            Path("evals/labels/v03_dev_50_recheck.jsonl"),
            Path("reports/judge_validation/faithfulness_v1_recheck.json"),
        )

    if args.compare:
        v02c_pq = sorted(Path("evals/results/per_query").glob("v0.2c_tuned_rag__*.jsonl"))[-1]
        v02b_pq = sorted(Path("evals/results/per_query").glob("v0.2b_hybrid_rerank__*.jsonl"))[-1]
        comp = {
            "kind": "comparison_report",
            "phase": "P5",
            "generated_at": dt.datetime.now(dt.UTC).isoformat(),
            "v03_run_id": report.run_id,
            "agent_stats": agent_stats,
            "v03_vs_v02c": compute_paired_comparison(v02c_pq, records),
            "v03_vs_v02b": compute_paired_comparison(v02b_pq, records),
        }
        comp_path = Path("reports/evals/phase5_v03_comparisons.json")
        comp_path.parent.mkdir(parents=True, exist_ok=True)
        comp_path.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "split": args.split,
                "report_path": str(report_path),
                "recall_at_5": report.metrics.recall_at_5,
                "hit_at_5": report.metrics.hit_at_5,
                "faithfulness_corrected": report.metrics.faithfulness_corrected,
                "answer_correctness": report.metrics.answer_correctness,
                "false_abstention_rate": report.metrics.false_abstention_rate,
                "coverage": report.metrics.coverage,
                "selective_accuracy": report.metrics.selective_accuracy,
                "abstention_accuracy": report.metrics.abstention_accuracy,
                "rbac_leak_count": report.metrics.rbac_leak_count,
                "agent_stats": agent_stats,
            }
        )
    )
    if agent_stats.get("stopped_early_cost_cap"):
        return 2
    if report.metrics.rbac_leak_count != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
