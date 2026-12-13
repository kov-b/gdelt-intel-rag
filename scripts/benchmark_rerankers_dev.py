#!/usr/bin/env python3
"""Measure DEV-split accuracy, CPU latency, and ONNX disk size across fastembed rerankers."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psycopg
from evals.metrics import (
    RetrievedEvalChunk,
    context_precision_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile_linear,
    recall_at_k,
)
from evals.review_cli import load_jsonl_items
from evals.schemas import ANSWERABLE_CATEGORIES, GoldenItem
from pgvector.psycopg import register_vector_async

from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.clock import build_eval_clock
from gdelt_intel.config import Settings
from gdelt_intel.config_hash import get_git_sha
from gdelt_intel.ingestion.embedder import FastEmbedder
from gdelt_intel.retrieval.dense import RetrievedChunk
from gdelt_intel.retrieval.hybrid import hybrid_retrieve
from gdelt_intel.retrieval.reranker import CrossEncoderReranker

CANDIDATE_RERANKERS: tuple[str, ...] = (
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "Xenova/ms-marco-MiniLM-L-12-v2",
    "jinaai/jina-reranker-v1-tiny-en",
    "jinaai/jina-reranker-v1-turbo-en",
    "BAAI/bge-reranker-base",
)
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _model_cache_size_mb(cache_dir: Path, model_name: str) -> float:
    slug = f"models--{model_name.replace('/', '--')}"
    target = cache_dir / slug
    if not target.exists():
        # Fallback: scan matching hub dirs for fastembed naming variants
        token = model_name.split("/")[-1].lower()
        candidates = [p for p in cache_dir.iterdir() if p.is_dir() and token in p.name.lower()]
        if not candidates:
            return 0.0
        target = candidates[0]
    total_bytes = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    return round(total_bytes / (1024 * 1024), 2)


def _to_eval_chunk(ch: RetrievedChunk) -> RetrievedEvalChunk:
    return RetrievedEvalChunk(
        chunk_id=ch.chunk_id,
        doc_id=ch.doc_id,
        tenant_id=ch.tenant_id,
        access_role=ch.access_role,
        text=ch.text,
    )


async def _gather_dev_candidates(
    settings: Settings,
    items: list[GoldenItem],
    ref_date: dt.date,
) -> list[tuple[GoldenItem, list[RetrievedChunk]]]:
    embedder = FastEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_dir,
        dim=settings.embedding_dim,
    )
    await embedder.embed_texts(["warmup"])
    eval_dsn = settings.eval_database_url.get_secret_value()
    rows: list[tuple[GoldenItem, list[RetrievedChunk]]] = []
    async with await psycopg.AsyncConnection.connect(eval_dsn) as conn:
        await register_vector_async(conn)
        for item in items:
            auth_ctx = RequestAuthContext(
                tenant_id=item.auth.tenant_id,
                role=item.auth.role,
                user_id=f"sweep-{item.qid}",
            )
            fused, _ = await hybrid_retrieve(
                conn,
                query=item.question,
                embedder=embedder,
                auth_ctx=auth_ctx,
                top_k=20,
                candidate_k=20,
                rrf_k=60,
                use_query_parser=True,
                query_prefix=_BGE_QUERY_PREFIX,
                ef_search=160,
                iterative_scan="relaxed_order",
                reference_date=ref_date,
            )
            rows.append((item, fused))
    return rows


async def _bench_one(
    model_name: str,
    cache_dir: Path,
    dev_rows: list[tuple[GoldenItem, list[RetrievedChunk]]],
) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    reranker = CrossEncoderReranker(model_name=model_name, cache_dir=cache_dir)
    # Run one warmup query so ORT session graphs are allocated, matching startup prewarm
    if dev_rows and dev_rows[0][1]:
        await reranker.rerank(query=dev_rows[0][0].question, chunks=dev_rows[0][1][:12], top_k=5)
    load_sec = round(time.perf_counter() - t_load0, 3)

    recalls_5: list[float] = []
    hits_5: list[float] = []
    mrrs_10: list[float] = []
    ndcgs_10: list[float] = []
    cps_5: list[float] = []
    latencies_ms: list[float] = []

    for item, fused in dev_rows:
        candidates = [c.model_copy(update={"text": c.text[:480]}) for c in fused[:12]]
        if not candidates:
            recalls_5.append(0.0)
            hits_5.append(0.0)
            mrrs_10.append(0.0)
            ndcgs_10.append(0.0)
            cps_5.append(0.0)
            latencies_ms.append(0.0)
            continue
        ordered, rerank_ms = await reranker.rerank(
            query=item.question,
            chunks=candidates,
            top_k=len(candidates),
        )
        latencies_ms.append(rerank_ms)
        ev = [_to_eval_chunk(c) for c in ordered]
        recalls_5.append(recall_at_k(ev, item.gold_spans, k=5))
        hits_5.append(hit_at_k(ev, item.gold_spans, k=5))
        mrrs_10.append(mrr_at_k(ev, item.gold_spans, k=10))
        ndcgs_10.append(ndcg_at_k(ev, item.gold_spans, k=10))
        cps_5.append(context_precision_at_k(ev, item.gold_spans, k=5))

    disk_mb = _model_cache_size_mb(cache_dir, model_name)
    return {
        "model": model_name,
        "recall_at_5": round(sum(recalls_5) / len(recalls_5), 4),
        "hit_at_5": round(sum(hits_5) / len(hits_5), 4),
        "mrr_at_10": round(sum(mrrs_10) / len(mrrs_10), 4),
        "ndcg_at_10": round(sum(ndcgs_10) / len(ndcgs_10), 4),
        "context_precision_at_5": round(sum(cps_5) / len(cps_5), 4),
        "rerank_p50_ms": round(percentile_linear(latencies_ms, 0.50), 2),
        "rerank_p95_ms": round(percentile_linear(latencies_ms, 0.95), 2),
        "cold_load_sec": load_sec,
        "disk_mb": disk_mb,
    }


def _rrf_only_baseline(dev_rows: list[tuple[GoldenItem, list[RetrievedChunk]]]) -> dict[str, Any]:
    r5 = [recall_at_k([_to_eval_chunk(c) for c in f], it.gold_spans, k=5) for it, f in dev_rows]
    h5 = [hit_at_k([_to_eval_chunk(c) for c in f], it.gold_spans, k=5) for it, f in dev_rows]
    m10 = [mrr_at_k([_to_eval_chunk(c) for c in f], it.gold_spans, k=10) for it, f in dev_rows]
    n10 = [ndcg_at_k([_to_eval_chunk(c) for c in f], it.gold_spans, k=10) for it, f in dev_rows]
    return {
        "model": "no_reranker_rrf_only",
        "recall_at_5": round(sum(r5) / len(r5), 4),
        "hit_at_5": round(sum(h5) / len(h5), 4),
        "mrr_at_10": round(sum(m10) / len(m10), 4),
        "ndcg_at_10": round(sum(n10) / len(n10), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark DEV-split rerankers (Z2.3).")
    parser.add_argument(
        "--dev-dataset",
        type=Path,
        default=Path("evals/datasets/golden_v1.0.0/dev.jsonl"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/retrieval/z2_reranker_dev_sweep.json"),
    )
    parser.add_argument("--reference-date", type=str, default=None)
    args = parser.parse_args(argv)

    if "test" in args.dev_dataset.name.lower():
        raise ValueError("Refusing to run reranker sweep against TEST split; use dev.jsonl only.")

    cfg = Settings()
    eval_clock = build_eval_clock(cfg, cli_date=args.reference_date)
    all_items = load_jsonl_items(args.dev_dataset)
    answerable = [it for it in all_items if it.category in ANSWERABLE_CATEGORIES]

    dev_rows = asyncio.run(_gather_dev_candidates(cfg, answerable, eval_clock.today()))
    rrf_base = _rrf_only_baseline(dev_rows)

    results: list[dict[str, Any]] = []
    for model_name in CANDIDATE_RERANKERS:
        print(f"[rerank_sweep] benchmarking {model_name} ...", file=sys.stderr, flush=True)
        row = asyncio.run(_bench_one(model_name, cfg.fastembed_cache_dir, dev_rows))
        results.append(row)
        print(
            f"[rerank_sweep] {model_name}: R@5={row['recall_at_5']:.4f} "
            f"MRR@10={row['mrr_at_10']:.4f} p50={row['rerank_p50_ms']}ms "
            f"p95={row['rerank_p95_ms']}ms disk={row['disk_mb']}MB",
            file=sys.stderr,
            flush=True,
        )

    db_name = urlparse(cfg.eval_database_url.get_secret_value()).path.lstrip("/")
    payload = {
        "schema_version": "1.0",
        "kind": "reranker_dev_sweep",
        "phase": "Z2.3",
        "git_sha": get_git_sha(),
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": {
            "path": str(args.dev_dataset),
            "split": "dev_answerable",
            "n_items": len(answerable),
            "reference_date": eval_clock.today().isoformat(),
            "database": db_name,
        },
        "candidate_k": 12,
        "passage_char_cap": 480,
        "rrf_baseline": rrf_base,
        "candidates": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
