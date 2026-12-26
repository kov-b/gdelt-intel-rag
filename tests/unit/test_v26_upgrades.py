"""Unit tests for v2.6 harness, retrieval, metrics, timeline, and faithfulness_v3 upgrades."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from evals.judges.faithfulness import _FAITHFULNESS_SYSTEM, FAITHFULNESS_PROMPT_VERSION
from pydantic import ValidationError
from scripts.validate_faithfulness_v3 import _parse_context_chunks

from gdelt_intel.agent.nodes import (
    _SYSTEM_CITED_ANSWER,
    _SYSTEM_TIMELINE_ANSWER,
    PROMPT_VERSION,
    _build_timeline_bucket_specs,
    _ingest_tool_results,
    parse_intent_node,
    rerank_and_compact_node,
)
from gdelt_intel.agent.nodes.guards import _deterministic_intent
from gdelt_intel.agent.nodes.retrieval import _pin_exact_id_matches, _rerank_excerpt
from gdelt_intel.agent.state import AgentDeps, AgentState, Intent
from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.config import Settings
from gdelt_intel.llm.base import LLMUsage
from gdelt_intel.mcp_server.tools import (
    _METRICS_SQL_BY_GROUP,
    EventMetricBucket,
    HybridSearchInput,
    QueryEventMetricsOutput,
    build_tool_manifest,
)
from gdelt_intel.retrieval.query_parser import QueryFilters


@pytest.mark.unit
def test_exact_id_query_with_date_range_stays_lookup() -> None:
    q = (
        "Between 2026-11-17 and 2026-11-19 in US, how many aggregated sources "
        "supported cluster [cls_09aba439a642bc89]?"
    )
    intent = _deterministic_intent(q, reference_date=dt.date(2026, 12, 13))
    assert intent.task == "lookup"
    assert intent.countries == ["US"]
    assert intent.date_from == "2026-11-17"
    assert intent.date_to == "2026-11-19"

    # Non-exact-ID multi-day query still routes to timeline.
    q_tl = "Summarize port disruptions in Germany between 2026-11-17 and 2026-11-25."
    intent_tl = _deterministic_intent(q_tl, reference_date=dt.date(2026, 12, 13))
    assert intent_tl.task == "timeline"


@pytest.mark.unit
async def test_parse_intent_prevents_llm_timeline_hijack_on_exact_id() -> None:
    class _TimelineBiasedLLM:
        model_name = "fake-llm"

        async def generate_structured(
            self,
            *,
            prompt: str,
            schema: Any,
            system_instruction: str,
            temperature: float = 0.0,
            max_output_tokens: int = 220,
        ) -> tuple[Any, LLMUsage]:
            del prompt, schema, system_instruction, temperature, max_output_tokens
            return (
                Intent(task="timeline", query_rewrite="cluster sources"),
                LLMUsage(model="fake-llm", input_tokens=20, output_tokens=10),
            )

    deps = AgentDeps(
        auth_ctx=RequestAuthContext(tenant_id="global_public", role="public", user_id="u-1"),
        mcp_client=object(),
        settings=Settings(_env_file=None),
        llm_client=_TimelineBiasedLLM(),
        reference_date=dt.date(2026, 12, 13),
    )
    out = await parse_intent_node(
        {
            "question": (
                "Between 2026-11-17 and 2026-11-19 in US, how many aggregated sources "
                "supported cluster [cls_09aba439a642bc89]?"
            ),
            "budgets": {},
            "flags": {},
        },
        {"configurable": {"deps": deps}},
    )
    assert out["intent"]["task"] == "lookup"


@pytest.mark.unit
def test_rerank_excerpt_preserves_late_control_annex_past_1024_chars() -> None:
    header = "# Policy Memo ACM-2028\n" + ("Background operational prose. " * 60)
    annex = (
        "\n## 5. Verified Control Annex\n"
        "Audited control record ACM-2028 mandates a binding operational reserve ceiling "
        "of 715 tonnes effective 2026-12-01."
    )
    full_text = header + annex
    assert len(full_text) > 1800
    excerpt = _rerank_excerpt(full_text, ["ACM-2028"], max_chars=1600)
    assert len(excerpt) <= 1600
    assert "Verified Control Annex" in excerpt
    assert "715 tonnes" in excerpt
    assert "# Policy Memo ACM-2028" in excerpt


@pytest.mark.unit
async def test_pin_exact_id_matches_survives_distractor_reranker_scores(tmp_path: Path) -> None:
    cid_distractor = str(uuid.UUID(int=1))
    cid_memo = str(uuid.UUID(int=2))
    cid_cluster = str(uuid.UUID(int=3))

    text_cache = {
        cid_distractor: "Generic English passage about maritime logistics and reserve policies.",
        cid_memo: "Control record ACM-2102 mandates a 420-hour ceiling.",
        cid_cluster: "Event [Cluster cls_780638d4cadc8b78] had 18 mentions.",
    }
    items = [
        {"chunk_id": cid_distractor, "title": "Generic Policy", "rerank_score": 5.0},
        {"chunk_id": cid_memo, "title": "ACM-2102", "rerank_score": -1.0},
        {"chunk_id": cid_cluster, "title": "GDELT Event", "rerank_score": -2.5},
    ]
    pinned = _pin_exact_id_matches(
        items,
        text_cache=text_cache,
        exact_ids=["cls_780638d4cadc8b78", "ACM-2102"],
        keep_top_k=2,
    )
    assert [it["chunk_id"] for it in pinned] == [cid_cluster, cid_memo]

    # End-to-end rerank_and_compact_node honors exact-ID pinning over distractors.
    class _DistractorReranker:
        async def rerank(
            self,
            *,
            query: str,
            chunks: list[Any],
            top_k: int,
        ) -> tuple[list[Any], float]:
            del query
            scored = []
            for ch in chunks:
                sc = 5.0 if str(ch.chunk_id) == cid_distractor else -3.0
                scored.append(ch.model_copy(update={"rerank_score": sc}))
            scored.sort(key=lambda c: -float(c.rerank_score or 0.0))
            return scored[:top_k], 1.0

    deps = AgentDeps(
        auth_ctx=RequestAuthContext(tenant_id="acme_corp", role="analyst", user_id="u-1"),
        mcp_client=object(),
        settings=Settings(_env_file=None, fastembed_cache_dir=tmp_path / "no_tok"),
        reranker=_DistractorReranker(),
        text_cache=dict(text_cache),
    )
    retrieved = [
        {
            "chunk_id": cid_distractor,
            "doc_id": cid_distractor,
            "score": 0.9,
            "tenant_id": "acme_corp",
            "access_role": "analyst",
            "source_type": "tenant_doc",
            "title": "Generic Policy",
        },
        {
            "chunk_id": cid_memo,
            "doc_id": cid_memo,
            "score": 0.4,
            "tenant_id": "acme_corp",
            "access_role": "analyst",
            "source_type": "tenant_doc",
            "title": "ACM-2102",
        },
        {
            "chunk_id": cid_cluster,
            "doc_id": cid_cluster,
            "score": 0.3,
            "tenant_id": "global_public",
            "access_role": "public",
            "source_type": "gdelt_event",
            "title": "GDELT Event",
        },
    ]
    state: AgentState = {
        "question": "Combining ACM-2102 and [cls_780638d4cadc8b78], state both metrics.",
        "intent": {"task": "lookup"},
        "retrieved": retrieved,
        "flags": {},
        "budgets": {},
    }
    rc = await rerank_and_compact_node(state, {"configurable": {"deps": deps}})
    top_ids = [it["chunk_id"] for it in rc["retrieved"][:2]]
    assert set(top_ids) == {cid_memo, cid_cluster}


@pytest.mark.unit
def test_metrics_schema_sql_and_filter_echo_metadata() -> None:
    for group_key in ("day", "root_code", "country"):
        assert "total_mentions" in _METRICS_SQL_BY_GROUP[group_key]

    out = QueryEventMetricsOutput(
        group_by="root_code",
        buckets=[
            EventMetricBucket(
                bucket="04",
                event_count=648,
                total_articles=1200,
                total_mentions=2500,
                mean_goldstein=1.5,
                mean_tone=0.2,
            )
        ],
        total_events=648,
        total_mentions=2500,
        filters={"date_from": "2026-11-14", "date_to": "2026-12-03", "country": "IN"},
    )
    assert out.total_mentions == 2500
    assert out.filters["country"] == "IN"

    deps = AgentDeps(
        auth_ctx=RequestAuthContext(tenant_id="global_public", role="public", user_id="u-m"),
        mcp_client=object(),
        settings=Settings(_env_file=None),
    )
    retrieved_by_id: dict[str, dict[str, Any]] = {}
    metrics_results: list[dict[str, Any]] = []
    handles: list[str] = []
    flags: dict[str, Any] = {}
    _ingest_tool_results(
        [
            (
                "query_event_metrics",
                out.model_dump(mode="json"),
                [],
                False,
                {"name": "query_event_metrics", "arguments": out.filters},
            )
        ],
        deps=deps,
        retrieved_by_id=retrieved_by_id,
        metrics_results=metrics_results,
        handles=handles,
        flags=flags,
    )
    assert retrieved_by_id["metrics:1"]["country"] == "IN"
    assert retrieved_by_id["metrics:1"]["event_date"] == "2026-11-14..2026-12-03"


@pytest.mark.unit
def test_hybrid_search_root_code_validation_and_timeline_bucket_spec() -> None:
    inp = HybridSearchInput(
        query="BE root code 01",
        date_from=dt.date(2026, 11, 15),
        date_to=dt.date(2026, 12, 3),
        countries=["BE"],
        source_types=["gdelt_event"],
        root_code="01",
        top_k=20,
    )
    assert inp.root_code == "01"
    with pytest.raises(ValidationError):
        HybridSearchInput(query="bad", root_code="ABC")

    assert QueryFilters(root_code="01").is_empty is False

    deps = AgentDeps(
        auth_ctx=RequestAuthContext(tenant_id="global_public", role="public", user_id="u-tl"),
        mcp_client=object(),
        settings=Settings(_env_file=None),
    )
    state: AgentState = {
        "question": (
            "List in chronological order all clustered GDELT events in BE under "
            "CAMEO root code 01 between 2026-11-15 and 2026-12-03."
        ),
        "intent": {
            "task": "timeline",
            "query_rewrite": "BE root code 01",
            "date_from": "2026-11-15",
            "date_to": "2026-12-03",
            "countries": ["BE"],
        },
    }
    specs = _build_timeline_bucket_specs(
        state,
        deps,
        metric_payloads=[{"buckets": [{"bucket": "2026-11-15", "event_count": 1}]}],
    )
    assert len(specs) == 1
    assert specs[0]["name"] == "hybrid_search"
    assert specs[0]["arguments"]["root_code"] == "01"
    assert specs[0]["arguments"]["source_types"] == ["gdelt_event"]
    assert specs[0]["arguments"]["top_k"] == 20
    assert specs[0]["arguments"]["date_from"] == "2026-11-15"
    assert specs[0]["arguments"]["date_to"] == "2026-12-03"


@pytest.mark.unit
def test_v26_constants_prompts_tools_lock_and_faithfulness_v3() -> None:
    assert PROMPT_VERSION == "v2.6"
    assert Settings(_env_file=None).harness_max_context_tokens == 4000
    assert "cls_..." in _SYSTEM_TIMELINE_ANSWER
    assert "up to 15" in _SYSTEM_TIMELINE_ANSWER
    assert "different record ID" in _SYSTEM_CITED_ANSWER

    assert FAITHFULNESS_PROMPT_VERSION == "faithfulness_v3"
    assert "EXCLUSIVITY CLAIMS" in _FAITHFULNESS_SYSTEM

    lock_data = json.loads(Path("config/tools.lock.json").read_text(encoding="utf-8"))
    assert build_tool_manifest()["manifest_sha256"] == lock_data["manifest_sha256"]

    raw_ctx = (
        "[a4ce34a5-0190-5ba4-b869-d7b90fa10d1c] Title A\nBody A\n\n---\n\n"
        "[80733a2c-f848-502a-a22a-570344d3ce6b] Title B\nBody B"
    )
    parsed_chunks = _parse_context_chunks(raw_ctx)
    assert len(parsed_chunks) == 2
    assert parsed_chunks[0].title == "Title A"
    assert parsed_chunks[1].text == "Body B"


@pytest.mark.unit
async def test_chronological_and_exact_id_retrieve_and_timeline_short_circuit() -> None:
    from gdelt_intel.retrieval.hybrid import hybrid_retrieve
    from gdelt_intel.retrieval.sparse import chronological_event_retrieve, exact_id_retrieve

    cid = uuid.UUID("00000000-0000-0000-0000-000000000101")
    did = uuid.UUID("10000000-0000-0000-0000-000000000101")

    class _FakeCursor:
        def __init__(self, rows: list[tuple[Any, ...]]) -> None:
            self._rows = rows
            self.executed: list[tuple[str, Any]] = []

        async def __aenter__(self) -> _FakeCursor:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def execute(self, sql: str, params: Any = None) -> None:
            self.executed.append((sql, params))

        async def fetchall(self) -> list[tuple[Any, ...]]:
            return self._rows

    class _FakeConn:
        def __init__(self, rows: list[tuple[Any, ...]]) -> None:
            self._rows = rows

        def transaction(self) -> _FakeConn:
            return self

        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def cursor(self) -> _FakeCursor:
            return _FakeCursor(self._rows)

    auth = RequestAuthContext(tenant_id="global_public", role="public", user_id="u-r")
    chrono_row = (
        cid,
        did,
        "global_public",
        "public",
        "gdelt_event",
        "https://news.example/1",
        "2026-11-15: Event",
        0,
        "On 2026-11-15 [Cluster cls_d4ea65b094ccbba7]",
        25,
        dt.date(2026, 11, 15),
        "BE",
        False,
        False,
    )
    hits = await chronological_event_retrieve(
        _FakeConn([chrono_row]),  # type: ignore[arg-type]
        auth_ctx=auth,
        filters=QueryFilters(
            date_from=dt.date(2026, 11, 15),
            date_to=dt.date(2026, 12, 3),
            countries=["BE"],
            root_code="01",
        ),
        top_k=15,
    )
    assert len(hits) == 1
    assert hits[0].chunk_id == cid
    assert hits[0].rrf_score == 1.0

    # hybrid_retrieve short-circuits directly to chronological_event_retrieve for root_code GDELT.
    class _NeverCalledEmbedder:
        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError(f"Should not embed during chrono root_code fetch: {texts}")

    h_hits, timings = await hybrid_retrieve(
        _FakeConn([chrono_row]),  # type: ignore[arg-type]
        query="BE root code 01",
        embedder=_NeverCalledEmbedder(),
        auth_ctx=auth,
        filters=QueryFilters(
            date_from=dt.date(2026, 11, 15),
            date_to=dt.date(2026, 12, 3),
            countries=["BE"],
            root_code="01",
        ),
        source_types=["gdelt_event"],
        top_k=15,
    )
    assert len(h_hits) == 1
    assert "chrono_event" in timings

    exact_row = (
        cid,
        did,
        "global_public",
        "public",
        "gdelt_event",
        "https://news.example/1",
        "Event",
        0,
        "Cluster cls_d4ea65b094ccbba7",
        25,
        dt.date(2026, 11, 15),
        "BE",
        2.0,
        False,
        False,
    )
    e_hits = await exact_id_retrieve(
        _FakeConn([exact_row]),  # type: ignore[arg-type]
        identifiers=["cls_d4ea65b094ccbba7"],
        auth_ctx=auth,
        top_k=5,
    )
    assert len(e_hits) == 1
    assert e_hits[0].fts_score == 2.0

    # rerank_and_compact_node preserves chronological order up to 15 on root_code timelines.
    deps = AgentDeps(
        auth_ctx=auth,
        mcp_client=object(),
        settings=Settings(_env_file=None),
        text_cache={str(cid): "On 2026-11-15 [Cluster cls_d4ea65b094ccbba7]"},
    )
    rc = await rerank_and_compact_node(
        {
            "question": "List in chronological order events in BE under CAMEO root code 01.",
            "intent": {"task": "timeline"},
            "retrieved": [
                {
                    "chunk_id": str(cid),
                    "doc_id": str(did),
                    "source_type": "gdelt_event",
                    "tenant_id": "global_public",
                    "access_role": "public",
                    "event_date": "2026-11-15",
                }
            ],
            "flags": {},
            "budgets": {},
        },
        {"configurable": {"deps": deps}},
    )
    assert [it["chunk_id"] for it in rc["retrieved"]] == [str(cid)]


@pytest.mark.unit
async def test_timeline_truncation_notice_when_more_than_15_events_match() -> None:
    from gdelt_intel.agent.nodes import finalize_node
    from gdelt_intel.retrieval.sparse import chronological_event_retrieve_with_total

    auth = RequestAuthContext(tenant_id="global_public", role="public", user_id="u-trunc")

    # 1. SQL helper exposes full COUNT(*) OVER() total_matched even when LIMIT caps returned rows.
    rows_20_of_23 = [
        (
            uuid.UUID(int=2000 + i),
            uuid.UUID(int=3000 + i),
            "global_public",
            "public",
            "gdelt_event",
            f"https://news.example/{i}",
            f"2026-11-{10 + (i % 15):02d}: Event {i}",
            0,
            f"On 2026-11-{10 + (i % 15):02d} [Cluster cls_{i:016x}]",
            25,
            dt.date(2026, 11, 10 + (i % 15)),
            "BE",
            False,
            False,
            23,
        )
        for i in range(20)
    ]

    class _FakeCur:
        async def __aenter__(self) -> _FakeCur:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def execute(self, sql: str, params: Any = None) -> None:
            del sql, params

        async def fetchall(self) -> list[tuple[Any, ...]]:
            return rows_20_of_23

    class _FakeConn:
        def transaction(self) -> _FakeConn:
            return self

        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def cursor(self) -> _FakeCur:
            return _FakeCur()

    hits, total_matched = await chronological_event_retrieve_with_total(
        _FakeConn(),  # type: ignore[arg-type]
        auth_ctx=auth,
        filters=QueryFilters(
            date_from=dt.date(2026, 11, 10),
            date_to=dt.date(2026, 12, 3),
            countries=["BE"],
            root_code="01",
        ),
        top_k=20,
    )
    assert len(hits) == 20
    assert total_matched == 23

    # 2. _ingest_tool_results -> rerank_and_compact_node -> finalize_node notifies user of cut.
    deps = AgentDeps(
        auth_ctx=auth,
        mcp_client=object(),
        settings=Settings(_env_file=None),
    )
    retrieved_by_id: dict[str, dict[str, Any]] = {}
    metrics_results: list[dict[str, Any]] = []
    handles: list[str] = []
    flags: dict[str, Any] = {}
    tool_items = [
        {
            "source_id": str(h.chunk_id),
            "doc_id": str(h.doc_id),
            "score": 1.0,
            "tenant_id": "global_public",
            "access_role": "public",
            "title": h.title,
            "event_date": h.event_date.isoformat() if h.event_date else None,
            "country": "BE",
            "source_type": "gdelt_event",
            "source_uri": h.source_uri,
            "snippet": h.text,
        }
        for h in hits
    ]
    _ingest_tool_results(
        [
            (
                "hybrid_search",
                {"items": tool_items, "total_matched": total_matched},
                [],
                False,
                {"name": "hybrid_search", "arguments": {"root_code": "01"}},
            )
        ],
        deps=deps,
        retrieved_by_id=retrieved_by_id,
        metrics_results=metrics_results,
        handles=handles,
        flags=flags,
    )
    assert flags["timeline_total_matched"] == 23

    rc = await rerank_and_compact_node(
        {
            "question": "List in chronological order events in BE under CAMEO root code 01.",
            "intent": {"task": "timeline"},
            "retrieved": list(retrieved_by_id.values()),
            "flags": flags,
            "budgets": {},
        },
        {"configurable": {"deps": deps}},
    )
    assert len(rc["retrieved"]) == 15
    assert rc["flags"]["timeline_truncated"] is True
    assert rc["flags"]["timeline_total_matched"] == 23
    assert rc["flags"]["timeline_shown_count"] == 15

    shown_entries = [
        {
            "date": str(it["event_date"]),
            "text": f"Event {idx}",
            "source_ids": [str(it["chunk_id"])],
        }
        for idx, it in enumerate(rc["retrieved"], start=1)
    ]
    fin = await finalize_node(
        {
            "question": "List in chronological order events in BE under CAMEO root code 01.",
            "intent": {"task": "timeline"},
            "retrieved": rc["retrieved"],
            "flags": rc["flags"],
            "abstained": False,
            "answer": {
                "rendered_text": "\n".join(
                    f"- {e['date']}: {e['text']} [1]" for e in shown_entries
                ),
                "timeline_entries": shown_entries,
                "citations": [{"index": 1, "chunk_id": str(rc["retrieved"][0]["chunk_id"])}],
            },
            "budgets": {},
        },
        {"configurable": {"deps": deps}},
    )
    assert fin["answer"]["timeline_truncated"] is True
    assert fin["answer"]["timeline_shown_count"] == 15
    assert fin["answer"]["timeline_total_matched"] == 23
    assert "Timeline truncated: showing 15 of 23 matching events" in fin["answer"]["rendered_text"]

    # 3. Untruncated case (<= 15 matched) emits no truncation notice.
    deps_small = AgentDeps(
        auth_ctx=auth,
        mcp_client=object(),
        settings=Settings(_env_file=None),
        text_cache={str(h.chunk_id): h.text for h in hits[:10]},
    )
    rc_small = await rerank_and_compact_node(
        {
            "question": "List in chronological order events in BE under CAMEO root code 01.",
            "intent": {"task": "timeline"},
            "retrieved": list(retrieved_by_id.values())[:10],
            "flags": {"timeline_total_matched": 10},
            "budgets": {},
        },
        {"configurable": {"deps": deps_small}},
    )
    assert len(rc_small["retrieved"]) == 10
    assert rc_small["flags"]["timeline_truncated"] is False
    fin_small = await finalize_node(
        {
            "question": "List in chronological order events in BE under CAMEO root code 01.",
            "intent": {"task": "timeline"},
            "retrieved": rc_small["retrieved"],
            "flags": rc_small["flags"],
            "abstained": False,
            "answer": {
                "rendered_text": "- 2026-11-10: Event 0 [1]",
                "timeline_entries": shown_entries[:10],
                "citations": [{"index": 1, "chunk_id": str(rc_small["retrieved"][0]["chunk_id"])}],
            },
            "budgets": {},
        },
        {"configurable": {"deps": deps_small}},
    )
    assert fin_small["answer"]["timeline_truncated"] is False
    assert "truncated" not in fin_small["answer"]["rendered_text"].lower()


@pytest.mark.unit
def test_per_query_full_ids_and_honest_recall_at_20() -> None:
    from evals.run_eval import _compute_report
    from evals.schemas import ItemAuth, PerQueryRecord

    all_cids = [uuid.UUID(int=5000 + i) for i in range(12)]
    all_dids = [uuid.UUID(int=6000 + i) for i in range(12)]
    rec = PerQueryRecord(
        qid="dev_timeline_001",
        split="dev",
        category="timeline",
        expected_behavior="answer",
        auth=ItemAuth(tenant_id="global_public", role="public"),
        question="List BE root 01 events.",
        retrieved_chunk_ids=all_cids,
        retrieved_doc_ids=all_dids,
        retrieved_scores=[1.0] * 12,
        retrieved_tenants_roles=["global_public:public"] * 12,
        retrieved_source_ids=[str(c) for c in all_cids] + ["metrics:1"],
        cited_chunk_ids=all_cids[:8],
        cited_source_ids=[str(c) for c in all_cids[:8]] + ["metrics:1"],
        abstained=False,
        answer_text="Timeline...",
        recall_at_5=0.416667,
        hit_at_5=1.0,
        mrr_at_10=1.0,
        ndcg_at_10=1.0,
        context_precision_at_5=1.0,
        citation_validity=1.0,
        rbac_leaked=False,
        stage_latency_ms={"total": 120.0},
        generation_usage=LLMUsage(model="fake", input_tokens=10, output_tokens=5),
    )
    assert len(rec.retrieved_chunk_ids) == 12
    assert len(rec.retrieved_source_ids) == 13
    assert len(rec.cited_chunk_ids) == 8
    assert "metrics:1" in rec.cited_source_ids

    # Without explicit recall_at_20_val, recall_at_20 MUST remain None (never copy recall_at_5).
    report_no_r20 = _compute_report(
        run_id="test_no_r20",
        pipeline_version="v2.6_agent_mcp",
        split="dev",
        snapshot_id="snap_v2",
        dataset_sha="abc123",
        corpus_stats={"documents": 100, "chunks": 100},
        settings=Settings(_env_file=None),
        llm_model="fake",
        judge_model="fake",
        tpr_tnr=None,
        records=[rec],
        per_query_rel_path="evals/results/per_query/test_no_r20.jsonl",
    )
    assert report_no_r20.metrics.recall_at_5 == pytest.approx(0.416667)
    assert report_no_r20.metrics.recall_at_20 is None

    # When recall_at_20_val IS explicitly recorded, report computes it accurately.
    rec_with_r20 = rec.model_copy(
        update={"stage_latency_ms": {"total": 120.0, "recall_at_20_val": 0.916667}}
    )
    report_with_r20 = _compute_report(
        run_id="test_with_r20",
        pipeline_version="v2.6_agent_mcp",
        split="dev",
        snapshot_id="snap_v2",
        dataset_sha="abc123",
        corpus_stats={"documents": 100, "chunks": 100},
        settings=Settings(_env_file=None),
        llm_model="fake",
        judge_model="fake",
        tpr_tnr=None,
        records=[rec_with_r20],
        per_query_rel_path="evals/results/per_query/test_with_r20.jsonl",
    )
    assert report_with_r20.metrics.recall_at_20 == pytest.approx(0.916667)


@pytest.mark.unit
async def test_timeline_truncation_without_root_code_avoids_fake_total() -> None:
    """Non-root-code timelines have only a candidate count, so notice says 'more may match'."""
    from gdelt_intel.agent.nodes import finalize_node

    auth = RequestAuthContext(tenant_id="global_public", role="public", user_id="u-noroot")
    cand_items = [
        {
            "chunk_id": str(uuid.UUID(int=7000 + i)),
            "doc_id": str(uuid.UUID(int=8000 + i)),
            "score": 1.0 - (i * 0.01),
            "tenant_id": "global_public",
            "access_role": "public",
            "title": f"Port event {i}",
            "event_date": f"2026-11-{10 + (i % 15):02d}",
            "country": "DE",
            "source_type": "gdelt_event",
            "source_uri": f"https://news.example/de/{i}",
        }
        for i in range(18)
    ]
    deps = AgentDeps(
        auth_ctx=auth,
        mcp_client=object(),
        settings=Settings(_env_file=None),
        text_cache={it["chunk_id"]: f"Port disruption {i}" for i, it in enumerate(cand_items)},
    )
    rc = await rerank_and_compact_node(
        {
            "question": "Summarize port disruptions in Germany between 2026-11-10 and 2026-11-25.",
            "intent": {"task": "timeline"},
            "retrieved": cand_items,
            "flags": {},
            "budgets": {},
        },
        {"configurable": {"deps": deps}},
    )
    assert len(rc["retrieved"]) == 15
    assert rc["flags"]["timeline_truncated"] is True
    assert rc["flags"]["timeline_total_matched"] is None
    assert rc["flags"]["timeline_total_matched_exact"] is False

    shown_entries = [
        {
            "date": str(it["event_date"]),
            "text": f"Port event {idx}",
            "source_ids": [str(it["chunk_id"])],
        }
        for idx, it in enumerate(rc["retrieved"], start=1)
    ]
    fin = await finalize_node(
        {
            "question": "Summarize port disruptions in Germany between 2026-11-10 and 2026-11-25.",
            "intent": {"task": "timeline"},
            "retrieved": rc["retrieved"],
            "flags": rc["flags"],
            "abstained": False,
            "answer": {
                "rendered_text": "\n".join(
                    f"- {e['date']}: {e['text']} [1]" for e in shown_entries
                ),
                "timeline_entries": shown_entries,
                "citations": [{"index": 1, "chunk_id": str(rc["retrieved"][0]["chunk_id"])}],
            },
            "budgets": {},
        },
        {"configurable": {"deps": deps}},
    )
    assert fin["answer"]["timeline_truncated"] is True
    assert fin["answer"]["timeline_total_matched"] is None
    assert (
        "Timeline truncated: showing 15 events; more may match (maximum 15 shown)."
        in fin["answer"]["rendered_text"]
    )
    assert "of 18 matching events" not in fin["answer"]["rendered_text"]


@pytest.mark.unit
def test_deterministic_timeline_scorer_same_set_ordered_and_intra_day_permutation() -> None:
    from evals.judges.correctness import score_timeline_item_correctness
    from evals.metrics import TIMELINE_SCORER_VERSION
    from evals.schemas import GoldenItem, GoldSpan, ItemAuth, TypedGoldAnswer

    item = GoldenItem(
        qid="dev_timeline_test",
        split="dev",
        category="timeline",
        question="List in chronological order events in GB under CAMEO root code 16.",
        auth=ItemAuth(tenant_id="global_public", role="public"),
        gold_spans=[
            GoldSpan(
                doc_id=uuid.UUID(int=9001),
                text="On 2026-11-16, A [Cluster cls_1111111111111111].",
            ),
            GoldSpan(
                doc_id=uuid.UUID(int=9002),
                text="On 2026-11-24, B [Cluster cls_2222222222222222].",
            ),
            GoldSpan(
                doc_id=uuid.UUID(int=9003),
                text="On 2026-11-24, C [Cluster cls_3333333333333333].",
            ),
            GoldSpan(
                doc_id=uuid.UUID(int=9004),
                text="On 2026-11-30, D [Cluster cls_4444444444444444].",
            ),
        ],
        gold_answer=TypedGoldAnswer(
            value_type="cluster_id_list",
            value=[
                "cls_1111111111111111",
                "cls_2222222222222222",
                "cls_3333333333333333",
                "cls_4444444444444444",
            ],
            unit="cluster_ids",
        ),
        expected_claims=[
            "Ordered clusters: cls_1111111111111111, cls_2222222222222222, "
            "cls_3333333333333333, cls_4444444444444444"
        ],
        expected_behavior="answer",
        created_by="test",
    )

    # 1. Exact order passes.
    ans_exact = (
        "- 2026-11-16: Event A [Cluster cls_1111111111111111]. [1]\n"
        "- 2026-11-24: Event B [Cluster cls_2222222222222222]. [2]\n"
        "- 2026-11-24: Event C [Cluster cls_3333333333333333]. [3]\n"
        "- 2026-11-30: Event D [Cluster cls_4444444444444444]. [4]"
    )
    v_exact = score_timeline_item_correctness(item, ans_exact)
    assert v_exact is not None
    assert v_exact.passed is True
    assert v_exact.prompt_version == TIMELINE_SCORER_VERSION
    assert v_exact.usage.input_tokens == 0

    # 2. Same-day permutation (cls_3333 before cls_2222, both 2026-11-24) ALSO passes.
    ans_swapped_same_day = (
        "- 2026-11-16: Event A [Cluster cls_1111111111111111]. [1]\n"
        "- 2026-11-24: Event C [Cluster cls_3333333333333333]. [2]\n"
        "- 2026-11-24: Event B [Cluster cls_2222222222222222]. [3]\n"
        "- 2026-11-30: Event D [Cluster cls_4444444444444444]. [4]"
    )
    v_same_day = score_timeline_item_correctness(item, ans_swapped_same_day)
    assert v_same_day is not None and v_same_day.passed is True

    # 3. Cross-day out-of-order (2026-11-30 before 2026-11-24) FAILS.
    ans_bad_order = (
        "- 2026-11-16: Event A [Cluster cls_1111111111111111]. [1]\n"
        "- 2026-11-30: Event D [Cluster cls_4444444444444444]. [2]\n"
        "- 2026-11-24: Event B [Cluster cls_2222222222222222]. [3]\n"
        "- 2026-11-24: Event C [Cluster cls_3333333333333333]. [4]"
    )
    v_bad_order = score_timeline_item_correctness(item, ans_bad_order)
    assert v_bad_order is not None and v_bad_order.passed is False
    assert "out of order" in v_bad_order.reason.lower()

    # 4. Missing cluster FAILS.
    ans_missing = (
        "- 2026-11-16: Event A [Cluster cls_1111111111111111]. [1]\n"
        "- 2026-11-24: Event B [Cluster cls_2222222222222222]. [2]\n"
        "- 2026-11-30: Event D [Cluster cls_4444444444444444]. [3]"
    )
    v_missing = score_timeline_item_correctness(item, ans_missing)
    assert v_missing is not None and v_missing.passed is False
    assert "missing=1" in v_missing.reason

    # 5. Extra cluster FAILS.
    ans_extra = ans_exact + "\n- 2026-11-30: Event E [Cluster cls_5555555555555555]. [5]"
    v_extra = score_timeline_item_correctness(item, ans_extra)
    assert v_extra is not None and v_extra.passed is False
    assert "extra=1" in v_extra.reason

    # 6. Wrong written date on a cluster line FAILS.
    ans_wrong_date = (
        "- 2026-11-20: Event A [Cluster cls_1111111111111111]. [1]\n"
        "- 2026-11-24: Event B [Cluster cls_2222222222222222]. [2]\n"
        "- 2026-11-24: Event C [Cluster cls_3333333333333333]. [3]\n"
        "- 2026-11-30: Event D [Cluster cls_4444444444444444]. [4]"
    )
    v_wrong_date = score_timeline_item_correctness(item, ans_wrong_date)
    assert v_wrong_date is not None and v_wrong_date.passed is False
    assert "date mismatch" in v_wrong_date.reason.lower()
