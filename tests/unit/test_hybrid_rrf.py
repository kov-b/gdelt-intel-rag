"""Unit and property tests for Reciprocal Rank Fusion (`rrf_fuse`) (§P3.2)."""

from __future__ import annotations

import uuid

import pytest

from gdelt_intel.retrieval.dense import RetrievedChunk
from gdelt_intel.retrieval.hybrid import rrf_fuse


def _chunk(seed: str, *, cos: float = 0.0, fts: float | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, seed),
        doc_id=uuid.uuid5(uuid.NAMESPACE_URL, f"doc/{seed}"),
        tenant_id="global_public",
        access_role="public",
        source_type="gdelt_event",
        text=f"text for {seed}",
        cosine_similarity=cos,
        fts_score=fts,
    )


@pytest.mark.unit
def test_rrf_order_invariance_and_input_immutability() -> None:
    a = _chunk("a", cos=0.9)
    b = _chunk("b", cos=0.8)
    c = _chunk("c", fts=0.7)
    d = _chunk("d", cos=0.6, fts=0.9)

    dense_list = [a, b, d]
    fts_list = [c, d]

    fused_1 = rrf_fuse([dense_list, fts_list], k=60)
    fused_2 = rrf_fuse([fts_list, dense_list], k=60)

    assert [x.chunk_id for x in fused_1] == [x.chunk_id for x in fused_2]
    assert [x.rrf_score for x in fused_1] == [x.rrf_score for x in fused_2]
    # Inputs remain unmutated (`rrf_score` still None)
    assert all(x.rrf_score is None for x in dense_list + fts_list)


@pytest.mark.unit
def test_rrf_monotonicity_duplicates_merged_and_tiebreak() -> None:
    # Shared item appears in both lists, strictly outranking single-list rank-2 item
    shared = _chunk("shared", cos=0.5, fts=None)
    shared_fts = _chunk("shared", cos=0.0, fts=0.8)
    only_r1 = _chunk("only_r1", cos=0.95)
    only_r2 = _chunk("only_r2", fts=0.95)

    # Duplicate inside same list is ignored on 2nd appearance
    fused = rrf_fuse([[only_r1, shared, shared], [only_r2, shared_fts]], k=60)
    by_id = {c.chunk_id: c for c in fused}
    assert len(fused) == 3
    assert by_id[shared.chunk_id].cosine_similarity == pytest.approx(0.5)
    assert by_id[shared.chunk_id].fts_score == pytest.approx(0.8)
    # 1/(60+2) + 1/(60+2) = 2/62 > 1/61
    assert fused[0].chunk_id == shared.chunk_id

    # Deterministic tie-breaking by str(chunk_id) when identical single-list ranks occur
    x = _chunk("item-alpha", cos=0.7)
    y = _chunk("item-beta", fts=0.7)
    tie_fused = rrf_fuse([[x], [y]], k=60)
    expected_ids = sorted([str(x.chunk_id), str(y.chunk_id)])
    assert [str(c.chunk_id) for c in tie_fused] == expected_ids
    assert tie_fused[0].rrf_score == tie_fused[1].rrf_score

    # Lower rank strictly increases RRF contribution
    for i in range(len(fused) - 1):
        assert (fused[i].rrf_score or 0.0) >= (fused[i + 1].rrf_score or 0.0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_exact_id_extraction_or_websearch_and_planner_upgrades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    import gdelt_intel.pipelines.hybrid_rag as hybrid_mod
    from gdelt_intel.agent.nodes import _ingest_tool_results, plan_tools_node
    from gdelt_intel.agent.nodes.planning import _build_safe_sandbox_metrics_sql
    from gdelt_intel.agent.state import AgentDeps
    from gdelt_intel.auth.context import RequestAuthContext
    from gdelt_intel.config import Settings
    from gdelt_intel.llm.base import LLMUsage
    from gdelt_intel.retrieval.sparse import _salient_or_websearch, extract_exact_identifiers

    q = (
        "Combining ACM-2014 (Gdansk Deepwater Yard) and event cluster "
        "[cls_7fb128f2c18ea86f] (2026-12-01), state both values."
    )
    assert extract_exact_identifiers(q) == ["cls_7fb128f2c18ea86f", "ACM-2014"]
    or_terms = _salient_or_websearch(q)
    assert or_terms.startswith("acm-2014 OR cls_7fb128f2c18ea86f")

    # HybridRAGPipeline skips query rewrite when exact IDs are present & parses filters from raw Q.
    class _FailIfRewrittenLLM:
        model_name = "fake"

        async def generate_text(self, **kwargs: Any) -> tuple[str, LLMUsage]:
            return "ok", LLMUsage(model="fake", input_tokens=5, output_tokens=2)

        async def generate_structured(self, **kwargs: Any) -> tuple[Any, LLMUsage]:
            raise AssertionError("Should skip query rewrite when exact IDs are present")

    class _DummyEmbedder:
        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    captured_calls: list[dict[str, Any]] = []

    async def _fake_hybrid_retrieve(
        *args: Any, **kwargs: Any
    ) -> tuple[list[Any], dict[str, float]]:
        captured_calls.append(dict(kwargs))
        return [], {"embed": 1.0, "dense": 1.0, "fts": 1.0, "rrf": 0.1}

    monkeypatch.setattr(hybrid_mod, "hybrid_retrieve", _fake_hybrid_retrieve)
    pipe = hybrid_mod.HybridRAGPipeline(
        embedder=_DummyEmbedder(),
        llm=_FailIfRewrittenLLM(),
        version="v0.2c",
        enable_query_rewrite=True,
    )
    auth = RequestAuthContext(tenant_id="acme_corp", role="analyst", user_id="u1")
    await pipe.run(conn=None, question=q, auth_ctx=auth)  # type: ignore[arg-type]
    assert captured_calls[0]["query"] == q

    # Agent planner: multi-hop exact IDs split into typed tenant_doc + gdelt_event hops.
    cfg = Settings(
        _env_file=None, mcp_allowed_tools="hybrid_search,query_event_metrics,run_sandbox"
    )
    deps = AgentDeps(settings=cfg, auth_ctx=auth, mcp_client=None)  # type: ignore[arg-type]
    res_mh = await plan_tools_node(
        {"question": q, "intent": {"task": "lookup", "countries": ["PL"]}, "flags": {}},
        {"configurable": {"deps": deps}},
    )
    assert len(res_mh["plan"]) == 2
    assert res_mh["plan"][0]["arguments"]["source_types"] == ["gdelt_event"]
    assert res_mh["plan"][1]["arguments"]["source_types"] == ["tenant_doc"]
    assert "date_from" not in res_mh["plan"][1]["arguments"]

    # Agent planner: metrics with explicit CAMEO root code passes root_code + plans run_sandbox.
    m_q = (
        "Using event metrics between 2026-11-14 and 2026-12-03, "
        "what is the total NumMentions sum for events in US under CAMEO root code 17?"
    )
    res_m = await plan_tools_node(
        {
            "question": m_q,
            "intent": {
                "task": "metrics",
                "countries": ["US"],
                "date_from": "2026-11-14",
                "date_to": "2026-12-03",
            },
            "flags": {},
        },
        {"configurable": {"deps": deps}},
    )
    tool_names = [p["name"] for p in res_m["plan"]]
    assert tool_names == ["query_event_metrics", "run_sandbox"]
    assert res_m["plan"][0]["arguments"]["root_code"] == "17"
    assert res_m["plan"][0]["arguments"]["group_by"] == "root_code"
    assert "root_code = '17'" in res_m["plan"][1]["arguments"]["code"]

    # Safe SQL builder rejects invalid literals.
    assert (
        _build_safe_sandbox_metrics_sql(
            date_from="2026-11-14; DROP TABLE events", date_to="2026-12-03"
        )
        is None
    )

    # _ingest_tool_results ingests run_sandbox output as sandbox_sql evidence.
    retrieved_by_id: dict[str, dict[str, Any]] = {}
    metrics_results: list[dict[str, Any]] = []
    _ingest_tool_results(
        [
            (
                "run_sandbox",
                {
                    "ok": True,
                    "language": "sql",
                    "rows": [{"event_count": 4, "total_mentions": 22, "total_articles": 11}],
                    "stdout": "",
                },
                [],
                False,
                res_m["plan"][1],
            )
        ],
        deps=deps,
        retrieved_by_id=retrieved_by_id,
        metrics_results=metrics_results,
        handles=[],
        flags={},
    )
    assert "sandbox:1" in retrieved_by_id
    assert retrieved_by_id["sandbox:1"]["source_type"] == "sandbox_sql"
    assert metrics_results[0]["total_events"] == 4
