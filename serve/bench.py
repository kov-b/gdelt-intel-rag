"""Async streaming RAG serving benchmark harness (TTFT, TPOT, p95, throughput, D1)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from gdelt_env.audit_rewards import load_tasks_jsonl
from gdelt_env.schemas import ANSWERABLE_FAMILIES, EnvTask
from gdelt_env.verifiers import verify_rollout
from serve.constrained import build_openai_structured_payload
from serve.pareto import ParetoPoint, render_pareto_svg
from serve.prompt_prefix import DEFAULT_SERVING_SYSTEM_PROMPT, build_prefix_cached_messages


class ConcurrencyMetrics(BaseModel):
    """Measured serving metrics at one concurrency level."""

    concurrency: int
    requests: int
    errors: int
    error_rate: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    req_per_sec: float
    output_tok_per_sec: float
    usd_per_1m_output_tokens: float
    schema_valid_rate: float
    exact_accuracy: float | None = None
    total_output_tokens: int


@dataclass(slots=True)
class _SingleRequestOutcome:
    ok: bool
    ttft_ms: float
    total_ms: float
    output_tokens: int
    content: str
    task: EnvTask | None = None


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (`0 <= p <= 100`)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 3)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(float(ordered[int(k)]), 3)
    d0 = ordered[f] * (c - k)
    d1 = ordered[c] * (k - f)
    return round(float(d0 + d1), 3)


def load_rag_workload(
    *,
    dev_jsonl: Path = Path("data/env_splits/dev.jsonl"),
    limit: int = 200,
    include_synthetic_long: bool = False,
) -> list[EnvTask]:
    """Load real RAG-shaped prompts from golden `dev.jsonl` (`2-4K` input tokens)."""
    tasks = load_tasks_jsonl(dev_jsonl)
    selected = tasks[:limit] if limit > 0 else list(tasks)
    if include_synthetic_long and selected:
        pad_text = " ".join(["archive_signal"] * 1200)
        base = selected[0].model_copy(deep=True)
        base.task_id = "synthetic_long_ctx_0000"
        if base.context_chunks:
            base.context_chunks[0].text = f"{base.context_chunks[0].text}\n{pad_text}"
        selected.append(base)
    return selected


def parse_sse_delta(line: str) -> tuple[str | None, int | None, bool]:
    """Parse one `data: ...` SSE line into `(delta_text, completion_tokens, is_done)`."""
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None, None, False
    raw = stripped.removeprefix("data:").strip()
    if raw == "[DONE]":
        return None, None, True
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None, None, False
    toks: int | None = None
    usage = payload.get("usage")
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        toks = int(usage["completion_tokens"])
    choices = payload.get("choices") or []
    delta_txt: str | None = None
    if choices and isinstance(choices[0], dict):
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        if isinstance(delta, dict) and delta.get("content") is not None:
            delta_txt = str(delta["content"])
    return delta_txt, toks, False


async def _run_single_stream(
    *,
    client: httpx.AsyncClient,
    endpoint: str,
    model: str,
    task: EnvTask,
    engine: Literal["vllm", "sglang", "openai"],
    max_tokens: int,
    constrained: bool,
    headers: dict[str, str],
) -> _SingleRequestOutcome:
    ctx_dicts = [c.model_dump(mode="json") for c in task.context_chunks]
    messages = build_prefix_cached_messages(
        system_prompt=DEFAULT_SERVING_SYSTEM_PROMPT,
        context_chunks=ctx_dicts,
        question=task.question,
    )
    if constrained:
        payload = build_openai_structured_payload(
            model=model,
            messages=messages,
            engine=engine,
            temperature=0.0,
            max_tokens=max_tokens,
            stream=True,
        )
    else:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    t0 = time.perf_counter()
    first_tok_at: float | None = None
    chunks: list[str] = []
    usage_tokens: int | None = None
    try:
        async with client.stream("POST", endpoint, json=payload, headers=headers) as resp:
            if resp.status_code >= 400:
                return _SingleRequestOutcome(
                    ok=False, ttft_ms=0.0, total_ms=0.0, output_tokens=0, content="", task=task
                )
            async for line in resp.aiter_lines():
                delta_txt, stream_toks, is_done = parse_sse_delta(line)
                if stream_toks is not None:
                    usage_tokens = stream_toks
                if delta_txt:
                    if first_tok_at is None:
                        first_tok_at = time.perf_counter()
                    chunks.append(delta_txt)
                if is_done:
                    break
        end_t = time.perf_counter()
        content = "".join(chunks)
        est_toks = usage_tokens if usage_tokens is not None else max(1, len(content.split()))
        ttft = ((first_tok_at or end_t) - t0) * 1000.0
        total = (end_t - t0) * 1000.0
        return _SingleRequestOutcome(
            ok=bool(content.strip()),
            ttft_ms=round(ttft, 3),
            total_ms=round(total, 3),
            output_tokens=est_toks,
            content=content,
            task=task,
        )
    except (httpx.HTTPError, TimeoutError):
        return _SingleRequestOutcome(
            ok=False, ttft_ms=0.0, total_ms=0.0, output_tokens=0, content="", task=task
        )


async def benchmark_concurrency_level(
    *,
    base_url: str,
    model: str,
    tasks: list[EnvTask],
    concurrency: int,
    engine: Literal["vllm", "sglang", "openai"] = "vllm",
    max_tokens: int = 350,
    gpu_hourly_usd: float = 0.0,
    constrained: bool = True,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    evaluate_quality: bool = True,
) -> ConcurrencyMetrics:
    """Execute one concurrency tier and compute TTFT/TPOT/p95/throughput/cost/quality."""
    endpoint = (
        base_url.rstrip("/")
        if base_url.rstrip("/").endswith("/v1/chat/completions")
        else f"{base_url.rstrip('/')}/v1/chat/completions"
    )
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    sem = asyncio.Semaphore(concurrency)
    wall_t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=60.0, transport=transport) as client:

        async def _worker(t: EnvTask) -> _SingleRequestOutcome:
            async with sem:
                return await _run_single_stream(
                    client=client,
                    endpoint=endpoint,
                    model=model,
                    task=t,
                    engine=engine,
                    max_tokens=max_tokens,
                    constrained=constrained,
                    headers=headers,
                )

        outcomes = await asyncio.gather(*(_worker(t) for t in tasks))
    wall_sec = max(1e-4, time.perf_counter() - wall_t0)

    ok_items = [o for o in outcomes if o.ok]
    errors = len(outcomes) - len(ok_items)
    ttfts = [o.ttft_ms for o in ok_items]
    totals = [o.total_ms for o in ok_items]
    tpots = [
        (o.total_ms - o.ttft_ms) / max(1, o.output_tokens - 1)
        for o in ok_items
        if o.output_tokens > 1
    ]
    total_out_toks = sum(o.output_tokens for o in ok_items)
    tok_per_sec = total_out_toks / wall_sec
    req_per_sec = len(ok_items) / wall_sec
    usd_per_1m = (
        (gpu_hourly_usd / (tok_per_sec * 3600.0)) * 1_000_000.0
        if (gpu_hourly_usd > 0.0 and tok_per_sec > 0.0)
        else 0.0
    )

    schema_ok = 0
    exact_hits = 0
    exact_den = 0
    for o in ok_items:
        assert o.task is not None  # noqa: S101
        rep = verify_rollout(o.task, o.content)
        if rep.format_valid:
            schema_ok += 1
        if o.task.family in ANSWERABLE_FAMILIES:
            exact_den += 1
            if rep.exact_correct and rep.citations_valid:
                exact_hits += 1

    schema_rate = round(schema_ok / len(ok_items), 4) if ok_items else 0.0
    exact_acc = round(exact_hits / exact_den, 4) if (evaluate_quality and exact_den > 0) else None
    return ConcurrencyMetrics(
        concurrency=concurrency,
        requests=len(outcomes),
        errors=errors,
        error_rate=round(errors / max(1, len(outcomes)), 4),
        ttft_p50_ms=percentile(ttfts, 50.0),
        ttft_p95_ms=percentile(ttfts, 95.0),
        tpot_p50_ms=percentile(tpots, 50.0),
        p50_latency_ms=percentile(totals, 50.0),
        p95_latency_ms=percentile(totals, 95.0),
        req_per_sec=round(req_per_sec, 3),
        output_tok_per_sec=round(tok_per_sec, 2),
        usd_per_1m_output_tokens=round(usd_per_1m, 4),
        schema_valid_rate=schema_rate,
        exact_accuracy=exact_acc,
        total_output_tokens=total_out_toks,
    )


def _write_bench_artifacts(
    *,
    report: dict[str, Any],
    out_json: Path | None,
    out_svg: Path | None,
    points: list[ParetoPoint],
    title: str,
    subtitle: str,
) -> None:
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_svg is not None and points:
        render_pareto_svg(points, out_svg, title=title, subtitle=subtitle)


async def run_serving_benchmark(
    *,
    base_url: str,
    model: str,
    engine: Literal["vllm", "sglang", "openai"] = "vllm",
    dev_jsonl: Path = Path("data/env_splits/dev.jsonl"),
    limit: int = 200,
    concurrencies: tuple[int, ...] = (1, 4, 8, 16, 32),
    gpu_hourly_usd: float = 0.0,
    gpu_type: str = "l4-spot",
    precision: Literal["bf16", "fp8"] = "bf16",
    constrained: bool = True,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    out_json: Path | None = None,
    out_svg: Path | None = None,
) -> dict[str, Any]:
    """Run full concurrency sweep and write serving benchmark report + optional Pareto SVG."""
    tasks = load_rag_workload(dev_jsonl=dev_jsonl, limit=limit, include_synthetic_long=True)
    results: list[ConcurrencyMetrics] = []
    for c in concurrencies:
        tier = await benchmark_concurrency_level(
            base_url=base_url,
            model=model,
            tasks=tasks,
            concurrency=c,
            engine=engine,
            gpu_hourly_usd=gpu_hourly_usd,
            constrained=constrained,
            api_key=api_key,
            transport=transport,
            evaluate_quality=(c == concurrencies[0]),
        )
        results.append(tier)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": engine,
        "model": model,
        "precision": precision,
        "gpu_type": gpu_type,
        "gpu_hourly_usd": gpu_hourly_usd,
        "constrained_decoding": constrained,
        "workload_tasks": len(tasks),
        "tiers": [r.model_dump(mode="json") for r in results],
    }

    pts = (
        [
            ParetoPoint(
                label=f"{engine}-{precision}@c={r.concurrency}",
                cost_usd_per_1k_queries=round((r.usd_per_1m_output_tokens / 1000.0) * 0.35, 4),
                p95_latency_ms=r.p95_latency_ms,
                exact_accuracy=results[0].exact_accuracy or 0.0,
            )
            for r in results
        ]
        if results
        else []
    )
    await asyncio.to_thread(
        _write_bench_artifacts,
        report=report,
        out_json=out_json,
        out_svg=out_svg,
        points=pts,
        title=f"Serving Sweep ({engine} / {model} / {precision})",
        subtitle=f"GPU={gpu_type} @ ${gpu_hourly_usd:.3f}/hr | workload={len(tasks)} DEV tasks",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run D1/D2 RAG serving benchmark sweep.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--engine", choices=["vllm", "sglang", "openai"], default="vllm")
    parser.add_argument("--precision", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--gpu-type", default="l4-spot")
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--concurrencies", default="1,4,8,16,32")
    parser.add_argument("--no-constrained", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("reports/serving/bench_latest.json"))
    parser.add_argument("--out-svg", type=Path, default=Path("reports/serving/bench_pareto.svg"))
    args = parser.parse_args()
    concs = tuple(int(x.strip()) for x in str(args.concurrencies).split(",") if x.strip())
    res = asyncio.run(
        run_serving_benchmark(
            base_url=args.base_url,
            model=args.model,
            engine=args.engine,
            precision=args.precision,
            gpu_type=args.gpu_type,
            gpu_hourly_usd=args.gpu_hourly_usd,
            limit=args.limit,
            concurrencies=concs,
            constrained=not args.no_constrained,
            out_json=args.out_json,
            out_svg=args.out_svg,
        )
    )
    print(json.dumps({"tiers": len(res["tiers"]), "out": str(args.out_json)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
