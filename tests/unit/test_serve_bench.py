"""Unit tests for Phase D1/D2 serving bench, prefix reuse, Pareto SVG, and D4 offline cascade."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from serve.bench import run_serving_benchmark
from serve.constrained import build_citation_response_schema, build_openai_structured_payload
from serve.eval_cascade_offline import run_offline_cascade_simulation
from serve.pareto import ParetoPoint, compute_pareto_frontier, render_pareto_svg
from serve.prompt_prefix import build_prefix_cached_messages, measure_prefix_reuse

from gdelt_env.schemas import ContextChunk, EnvTask, TypedGold


def _make_dev_tasks(tmp_dir: Path) -> Path:
    chunks = [
        ContextChunk(
            chunk_id="c-100",
            doc_id="d-100",
            tenant_id="global_public",
            access_role="public",
            event_date="2026-11-20",
            text=(
                'On 2026-11-20, PORT (NLD) logged "Consult" (CAMEO 040). '
                "Aggregated coverage: 2 sources, 5 articles, 19 mentions."
            ),
            text_sha256="a" * 64,
            score=0.95,
        )
    ]
    tasks = [
        EnvTask(
            task_id="dev_ev_00",
            split="dev",
            family="event_count",
            question="How many mentions for the port consultation on 2026-11-20?",
            auth_tenant="acme_corp",
            auth_role="public",
            expected_behavior="answer",
            gold=TypedGold(value_type="number", value=19, unit="mentions"),
            gold_doc_ids=["d-100"],
            context_chunks=chunks,
        ),
        EnvTask(
            task_id="dev_mh_01",
            split="dev",
            family="event_policy_multihop",
            question="Combine ceiling and cameo.",
            auth_tenant="acme_corp",
            auth_role="analyst",
            expected_behavior="answer",
            gold=TypedGold(value_type="text", value="19; 040"),
            gold_doc_ids=["d-100", "d-100"],
            context_chunks=chunks,
        ),
        EnvTask(
            task_id="dev_unans_02",
            split="dev",
            family="unanswerable",
            question="What Antarctica reserve ceiling applies?",
            auth_tenant="acme_corp",
            auth_role="public",
            expected_behavior="abstain",
            context_chunks=chunks,
        ),
    ]
    p = tmp_dir / "dev.jsonl"
    p.write_text("\n".join(t.model_dump_json() for t in tasks) + "\n", encoding="utf-8")
    return p


@pytest.mark.unit
def test_prefix_caching_constrained_schema_and_pareto_svg(tmp_path: Path) -> None:
    """Prefix ordering shares long prefix, constrained schema sets xgrammar, and SVG renders."""
    shared_chunks = [
        {"chunk_id": "c-2", "doc_id": "d-1", "text": "Paragraph B " * 40},
        {"chunk_id": "c-1", "doc_id": "d-1", "text": "Paragraph A " * 40},
    ]
    m1 = build_prefix_cached_messages(context_chunks=shared_chunks, question="What is metric 1?")
    m2 = build_prefix_cached_messages(context_chunks=shared_chunks, question="What is metric 2?")
    assert m1[0]["role"] == "system"
    assert m1[1]["content"].index("[c-1]") < m1[1]["content"].index("[c-2]")

    stats = measure_prefix_reuse(
        [m1[0]["content"] + m1[1]["content"], m2[0]["content"] + m2[1]["content"]]
    )
    assert stats["prefix_reuse_ratio"] > 0.9

    schema = build_citation_response_schema()
    assert "sentences" in schema["properties"]
    payload = build_openai_structured_payload(model="Qwen/Qwen3-8B", messages=m1, engine="vllm")
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert payload["extra_body"]["guided_decoding_backend"] == "xgrammar"

    pts = [
        ParetoPoint(
            label="a", cost_usd_per_1k_queries=0.1, p95_latency_ms=400.0, exact_accuracy=0.80
        ),
        ParetoPoint(
            label="dominated",
            cost_usd_per_1k_queries=0.3,
            p95_latency_ms=700.0,
            exact_accuracy=0.75,
        ),
        ParetoPoint(
            label="b", cost_usd_per_1k_queries=0.25, p95_latency_ms=500.0, exact_accuracy=0.95
        ),
    ]
    front = compute_pareto_frontier(pts)
    assert [p.label for p in front] == ["a", "b"]
    svg_path = render_pareto_svg(pts, tmp_path / "pareto.svg")
    assert svg_path.is_file()
    assert "<svg" in svg_path.read_text(encoding="utf-8")


@pytest.mark.unit
async def test_streaming_serving_benchmark_sweep(tmp_path: Path) -> None:
    """`serve.bench` measures TTFT, TPOT, throughput, USD/1M tok, schema validity & quality."""
    dev_jsonl = _make_dev_tasks(tmp_path)
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def stream_chat(request: Request) -> StreamingResponse:
        body = await request.json()
        assert body["stream"] is True

        async def _gen() -> AsyncIterator[bytes]:
            reply = json.dumps(
                {"answer": "19 mentions", "citations": ["c-100"], "abstained": False}
            )
            mid = len(reply) // 2
            for part in (reply[:mid], reply[mid:]):
                chunk = {"choices": [{"delta": {"content": part}}]}
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                await asyncio.sleep(0.002)
            usage_chunk = {"choices": [], "usage": {"completion_tokens": 12}}
            yield f"data: {json.dumps(usage_chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    out_json = tmp_path / "bench.json"
    out_svg = tmp_path / "bench.svg"
    report = await run_serving_benchmark(
        base_url="http://mock-vllm",
        model="Qwen/Qwen3-8B",
        engine="vllm",
        dev_jsonl=dev_jsonl,
        limit=3,
        concurrencies=(1, 2),
        gpu_hourly_usd=0.32,
        precision="fp8",
        transport=httpx.ASGITransport(app=app),
        out_json=out_json,
        out_svg=out_svg,
    )
    assert len(report["tiers"]) == 2
    tier0 = report["tiers"][0]
    assert tier0["requests"] == 4  # 3 tasks + 1 synthetic long context
    assert tier0["errors"] == 0
    assert tier0["ttft_p50_ms"] > 0.0
    assert tier0["output_tok_per_sec"] > 0.0
    assert tier0["usd_per_1m_output_tokens"] > 0.0
    assert tier0["schema_valid_rate"] == 1.0
    assert tier0["exact_accuracy"] is not None
    assert out_json.is_file()
    assert out_svg.is_file()


@pytest.mark.unit
async def test_offline_cascade_sim_improves_over_self_hosted_and_cuts_cost(tmp_path: Path) -> None:
    """Offline D4 cascade beats self-hosted exact accuracy while costing less than always-hosted."""
    dev_jsonl = Path("data/env_splits/dev.jsonl")
    rep = await run_offline_cascade_simulation(
        dev_jsonl=dev_jsonl,
        out_json=tmp_path / "cascade_sim.json",
        out_svg=tmp_path / "cascade_pareto.svg",
    )
    assert rep["offline_simulation"] is True
    cfgs = rep["configurations"]
    assert (
        cfgs["verifier_cascade"]["answerable_exact"]["mean"]
        > cfgs["always_self_hosted"]["answerable_exact"]["mean"]
    )
    assert (
        cfgs["verifier_cascade"]["cost_usd_per_1k_queries"]
        < cfgs["always_hosted"]["cost_usd_per_1k_queries"]
    )
    assert (tmp_path / "cascade_pareto.svg").is_file()
