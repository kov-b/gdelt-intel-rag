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
