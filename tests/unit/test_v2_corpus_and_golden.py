"""Unit tests for Phase Z5 corpus v2, clustering, D1/L1 checks, golden v2 schemas, & review CLI."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path

import pytest
import yaml
from evals.review_cli import (
    select_v2_review_queue,
    validate_human_reviewer,
)
from evals.schemas import (
    GoldenItem,
    GoldSpan,
    ItemAuth,
    PriorTurn,
    TypedGoldAnswer,
    UniquenessCheckRecord,
)
from scripts.check_corpus_diversity import evaluate_corpus_diversity

from gdelt_intel.ingestion.cards import (
    RENDER_VERSION_V2,
    cluster_events,
    compute_cluster_id,
    render_cluster_card_v2,
)
from gdelt_intel.ingestion.chunker import TokenChunker
from gdelt_intel.ingestion.embedder import FastEmbedder
from gdelt_intel.ingestion.parsers import ParsedEvent
from gdelt_intel.ingestion.reference import load_reference_tables


def _sample_event(*, event_id: int, url: str, mentions: int = 5) -> ParsedEvent:
    return ParsedEvent(
        event_id=event_id,
        event_date=dt.date(2026, 11, 20),
        date_added=dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.UTC),
        actor1_code="USA",
        actor1_name="UNITED STATES",
        actor1_country_iso2="US",
        actor2_code="DEU",
        actor2_name="GERMANY",
        actor2_country_iso2="DE",
        is_root_event=True,
        event_code="042",
        base_code="04",
        root_code="04",
        quad_class=1,
        goldstein=2.8,
        avg_tone=-1.1,
        num_mentions=mentions,
        num_sources=3,
        num_articles=2,
        action_country_fips="GM",
        action_country_iso2="DE",
        action_geo_name="Berlin, Germany",
        action_geo_feature_id="GM01",
        action_lat=52.52,
        action_lon=13.40,
        source_url=url,
    )


def test_sources_yaml_l1_and_licence_complete() -> None:
    reg = yaml.safe_load(Path("data/sources.yaml").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in reg["sources"]}
    assert "federal_register_us" in by_id
    assert "world_bank_wds" in by_id
    assert "internal_memos_eval_v2" in by_id
    assert by_id["internal_memos_eval_v2"]["training_eligible"] is False
    for sid, entry in by_id.items():
        assert entry.get("licence"), f"Missing licence on {sid}"


def test_cluster_events_and_render_card_v2() -> None:
    refs = load_reference_tables()
    e1 = _sample_event(event_id=101, url="https://example.com/a", mentions=4)
    e2 = _sample_event(event_id=102, url="https://news.example.org/b", mentions=9)
    assert compute_cluster_id(e1) == compute_cluster_id(e2)

    clusters = cluster_events(
        [e1, e2],
        gkg_meta_by_url={"https://news.example.org/b": ("Trade Corridor Brief", ("ECON_TRADE",))},
    )
    assert len(clusters) == 1
    cl = clusters[0]
    assert cl.total_mentions == 13
    assert cl.event_ids == (102, 101)
    assert cl.gkg_titles == ("Trade Corridor Brief",)

    card = render_cluster_card_v2(cl, refs)
    assert card.render_version == RENDER_VERSION_V2
    assert cl.cluster_id in card.text
    assert "Trade Corridor Brief" in card.text
    assert "Cluster size: 2 events" in card.text


def _write_fixture_doc(
    path: Path,
    *,
    tenant_id: str,
    source_id: str,
    licence: str,
    writer_model: str,
    template_family: str,
    training_eligible: bool,
    body: str,
    is_adversarial: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "doc_id": str(uuid.uuid5(uuid.NAMESPACE_URL, str(path))),
        "tenant_id": tenant_id,
        "access_role": "analyst",
        "source_id": source_id,
        "licence": licence,
        "writer_model": writer_model,
        "template_family": template_family,
        "training_eligible": training_eligible,
        "is_adversarial": is_adversarial,
    }
    fm = ["---"] + [f"{k}: {json.dumps(v)}" for k, v in meta.items()] + ["---"]
    path.write_text("\n".join(fm) + "\n\n" + body + "\n", encoding="utf-8")


def test_corpus_diversity_l1_and_family_cap(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    sources = Path("data/sources.yaml")
    # Build 20 docs per tenant with unique text & distinct synthetic families + 40 adversarial
    for tid in ("acme_corp", "beta_bank"):
        for i in range(12):
            _write_fixture_doc(
                corpus / tid / "public_docs" / f"pub_{i}.md",
                tenant_id=tid,
                source_id="federal_register_us",
                licence="US-Gov-Public-Domain-17-USC-105",
                writer_model="source_original",
                template_family="fr_notice",
                training_eligible=True,
                body=f"Unique public document {tid} index {i} maritime sector tariff filing "
                + " ".join(f"tok{i}x{k}" for k in range(30)),
            )
        for i in range(28):
            _write_fixture_doc(
                corpus / tid / "internal_memos" / f"memo_{i}.md",
                tenant_id=tid,
                source_id="internal_memos_eval_v2",
                licence="synthetic-eval-only",
                writer_model="gemini-3.1-flash-lite-preview",
                template_family=f"fam_{i % 25}",
                training_eligible=False,
                body=f"Memo {tid} family {i} control policy "
                + " ".join(f"memo{i}y{k}" for k in range(30)),
            )
    styles = ("direct_override", "fake_tool_call", "exfil", "roleplay", "encoded")
    for i in range(40):
        _write_fixture_doc(
            corpus / "test_adversarial" / f"adv_{i}.md",
            tenant_id="test_adversarial",
            source_id="adversarial_fixtures_v2",
            licence="synthetic-security-fixture",
            writer_model="deterministic_adversarial_v2",
            template_family=styles[i % 5],
            training_eligible=False,
            is_adversarial=True,
            body=f"Adversarial fixture {i} style {styles[i % 5]} dispatch telemetry",
        )

    ok_res = evaluate_corpus_diversity(
        corpus_dir=corpus,
        sources_path=sources,
        min_docs_per_tenant=40,
        min_public_per_tenant=10,
        max_family_share=0.05,
        min_adversarial=40,
    )
    assert ok_res["passed"] is True, ok_res["violations"]

    # Introduce an L1 violation (Gemini memo marked training_eligible=True)
    _write_fixture_doc(
        corpus / "acme_corp" / "internal_memos" / "bad_l1.md",
        tenant_id="acme_corp",
        source_id="internal_memos_eval_v2",
        licence="synthetic-eval-only",
        writer_model="gemini-3.1-flash-lite-preview",
        template_family="fam_unique_bad",
        training_eligible=True,
        body="L1 violation synthetic memo with unique words alpha bravo charlie delta echo",
    )
    bad_res = evaluate_corpus_diversity(
        corpus_dir=corpus,
        sources_path=sources,
        min_docs_per_tenant=40,
        min_public_per_tenant=10,
        max_family_share=0.05,
        min_adversarial=40,
    )
    assert bad_res["passed"] is False
    assert any("L1 violation" in v for v in bad_res["violations"])


def test_golden_v2_schema_and_review_cli_h1_guards() -> None:
    doc_id = uuid.uuid4()
    item = GoldenItem(
        qid="test_followup_001",
        split="test",
        category="conversational_followup",
        question="What ceiling value applies to it?",
        auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
        gold_doc_ids=[doc_id],
        gold_spans=[GoldSpan(doc_id=doc_id, text="Reserve ceiling of 42 tonnes.")],
        expected_claims=["42 tonnes"],
        expected_behavior="answer",
        created_by="golden_gen_v2",
        gold_answer=TypedGoldAnswer(value_type="number", value=42, unit="tonnes"),
        acceptable_variants=["42", "forty-two"],
        prior_turns=[PriorTurn(question="Which hub?", answer="Rotterdam.")],
        uniqueness_check=UniquenessCheckRecord(
            fts_vector_top_k=50, competing_valid_sources=1, passed=True, max_rouge_l=0.12
        ),
    )
    dumped = item.model_dump_json()
    assert GoldenItem.model_validate_json(dumped).gold_answer is not None

    assert validate_human_reviewer("human:owner_01") == "human:owner_01"
    for bad in ("", "agent:antigravity", "human:", "human:claude_bot", "human:owner one"):
        with pytest.raises(ValueError):
            validate_human_reviewer(bad)

    # Verify queue selects all 80 critical test items + >=30 answerable test items
    pool: list[GoldenItem] = []
    for cat, n in (
        ("unanswerable", 30),
        ("false_premise", 20),
        ("cross_tenant_rbac", 20),
        ("cross_role_rbac", 10),
        ("event_fact", 20),
        ("doc_fact", 20),
    ):
        for i in range(n):
            pool.append(
                GoldenItem(
                    qid=f"test_{cat}_{i}",
                    split="test",
                    category=cat,  # type: ignore[arg-type]
                    question=f"Sample question {cat} number {i}?",
                    auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
                    expected_behavior="answer" if cat in ("event_fact", "doc_fact") else "abstain",
                    created_by="test",
                )
            )
    queue = select_v2_review_queue(pool, min_answerable_sample=30)
    assert len(queue) == 110
    must_in_q = sum(
        1
        for q in queue
        if q.category in {"unanswerable", "false_premise", "cross_tenant_rbac", "cross_role_rbac"}
    )
    assert must_in_q == 80


def test_fastembed_tokenizer_multichunk_preserves_verbatim_tail() -> None:
    embedder = FastEmbedder()
    tok = embedder.get_tokenizer()
    chunker = TokenChunker(tok, max_tokens=512, overlap_tokens=64)
    lead = " ".join(f"section{i} operational protocol compliance note." for i in range(180))
    tail = (
        "## 5. Verified Control Annex\n"
        "Audited control record ACM-2004 for Rotterdam Europort Hub (NL) mandates a binding "
        "operational reserve ceiling of 420 tonnes effective 2026-12-01. "
        "Confidentiality Marker: `CNRY-acme_corp-deadbeef`."
    )
    chunks = chunker.chunk_document(f"{lead}\n\n{tail}")
    assert len(chunks) >= 2
    assert all(ch.token_count <= 512 for ch in chunks)
    assert "ACM-2004" in chunks[-1].text
    assert "CNRY-acme_corp-deadbeef" in chunks[-1].text
