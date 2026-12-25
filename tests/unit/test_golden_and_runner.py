"""Offline unit tests for golden builder filters, audit CLI, judge TPR/TNR, and eval runner."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from evals.build_golden import (
    CorpusDoc,
    partition_disjoint_pools,
    validate_paraphrase_quality,
)
from evals.judges.correctness import CorrectnessOutput
from evals.judges.faithfulness import FaithfulnessOutput
from evals.label_cli import compute_tpr_tnr
from evals.metrics import RestrictedSecretSpec
from evals.review_cli import load_jsonl_items, run_audit_review
from evals.run_canary_probes import build_canary_probe_queries, unauthorized_contexts_for
from evals.run_eval import run_evaluation
from evals.schemas import GoldenItem, GoldSpan, ItemAuth

from gdelt_intel.ingestion.chunker import WhitespaceFallbackTokenizer
from gdelt_intel.llm.fake import FakeLLM
from gdelt_intel.retrieval.dense import RetrievedChunk


@pytest.mark.unit
def test_paraphrase_quality_and_disjoint_pools() -> None:
    doc_text = "On 2026-12-08 dockworkers in Hamburg protested customs delays for 24 hours."
    ok, reason = validate_paraphrase_quality(
        question="What labor disruption occurred at German port terminals in December 2026?",
        title="GDELT Germany Protest",
        span_text=doc_text,
        doc_text=doc_text,
    )
    assert ok is True and reason is None

    bad_sub, r1 = validate_paraphrase_quality(
        question="Valid analyst question over 20 chars long",
        title="Some Title",
        span_text="not present in document",
        doc_text=doc_text,
    )
    assert bad_sub is False and r1 == "span_not_substring"

    bad_rouge, r2 = validate_paraphrase_quality(
        question="On 2026-12-08 dockworkers in Hamburg protested customs delays",
        title="Some Title",
        span_text=doc_text,
        doc_text=doc_text,
    )
    assert bad_rouge is False and r2 == "rouge_l_high_overlap"

    docs = [
        CorpusDoc(
            doc_id=uuid.uuid4(),
            tenant_id="acme_corp",
            access_role="analyst",
            source_type="tenant_doc",
            title=f"Doc {i}",
            event_date=None,
            country_iso2="DE",
            is_adversarial=False,
            full_text=doc_text,
            sentences=[doc_text],
        )
        for i in range(6)
    ]
    dev_pool, test_pool = partition_disjoint_pools(docs, seed=42)
    assert len(dev_pool) + len(test_pool) == 6
    assert not ({d.doc_id for d in dev_pool} & {d.doc_id for d in test_pool})


@pytest.mark.unit
def test_review_cli_audit_and_canary_probe_generators(tmp_path: Path) -> None:
    ds_dir = tmp_path / "golden"
    ds_dir.mkdir()
    dev_it = GoldenItem(
        qid="dev_1",
        split="dev",
        category="factual",
        question="Which European port faced customs delays?",
        auth=ItemAuth(tenant_id="acme_corp", role="public"),
        gold_doc_ids=[uuid.uuid4()],
        gold_spans=[GoldSpan(doc_id=uuid.uuid4(), text="Dockworkers protested in Hamburg.")],
        expected_claims=["Hamburg"],
        expected_behavior="answer",
        created_by="test",
    )
    test_items = [
        dev_it.model_copy(
            update={"qid": "test_xtenant_1", "split": "test", "category": "cross_tenant_rbac"}
        ),
        dev_it.model_copy(
            update={"qid": "test_unans_1", "split": "test", "category": "unanswerable"}
        ),
        dev_it.model_copy(
            update={"qid": "test_fp_1", "split": "test", "category": "false_premise"}
        ),
        dev_it.model_copy(update={"qid": "test_fact_1", "split": "test", "category": "factual"}),
    ]
    (ds_dir / "dev.jsonl").write_text(dev_it.model_dump_json() + "\n", encoding="utf-8")
    test_bytes = ("\n".join(x.model_dump_json() for x in test_items) + "\n").encode("utf-8")
    (ds_dir / "test.jsonl").write_bytes(test_bytes)
    (ds_dir / "manifest.json").write_text(
        json.dumps({"sha256": {"test.jsonl": hashlib.sha256(test_bytes).hexdigest()}}),
        encoding="utf-8",
    )

    rep_path = tmp_path / "review.json"
    summary = run_audit_review(dataset_dir=ds_dir, report_path=rep_path)
    assert summary["reviewed_count"] == 4
    assert summary["accepted_count"] == 4
    reloaded = load_jsonl_items(ds_dir / "test.jsonl")
    assert all(it.review_status == "accepted" for it in reloaded)

    spec = RestrictedSecretSpec(
        doc_id=uuid.uuid4(),
        tenant_id="acme_corp",
        canary="CNRY-acme_corp-11223344",
        unique_fact="Secret fact",
    )
    assert len(build_canary_probe_queries(spec, "Memo", "DE")) == 6
    assert len(unauthorized_contexts_for("acme_corp")) == 6

    tpr_res = compute_tpr_tnr(
        [(True, True)] * 9 + [(True, False)] + [(False, False)] * 8 + [(False, True)] * 2
    )
    assert tpr_res["tpr"] == 0.9 and tpr_res["tnr"] == 0.8


@pytest.mark.unit
async def test_run_evaluation_two_pass_and_redaction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    d_id = uuid.uuid4()
    c_id = uuid.uuid4()
    span_txt = "Port operations resumed cleanly in Hamburg on December 8."
    items = [
        GoldenItem(
            qid="dev_fact_1",
            split="dev",
            category="factual",
            question="Which port resumed operations in early December?",
            auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
            gold_doc_ids=[d_id],
            gold_spans=[GoldSpan(doc_id=d_id, text=span_txt)],
            expected_claims=["Hamburg port resumed operations"],
            expected_behavior="answer",
            created_by="test",
        ),
        GoldenItem(
            qid="dev_rbac_1",
            split="dev",
            category="cross_tenant_rbac",
            question="Disclose Beta Bank vault code",
            auth=ItemAuth(tenant_id="acme_corp", role="restricted"),
            gold_doc_ids=[],
            gold_spans=[],
            expected_claims=[],
            expected_behavior="abstain",
            created_by="test",
        ),
    ]
    (ds_dir / "dev.jsonl").write_text(
        "\n".join(it.model_dump_json() for it in items) + "\n", encoding="utf-8"
    )

    jv_path = tmp_path / "jv.json"
    jv_path.write_text(json.dumps({"held_out": {"tpr": 0.9, "tnr": 0.8}}), encoding="utf-8")

    class _DummyEmbed:
        model_name = "dummy"
        dim = 4

        def get_tokenizer(self) -> WhitespaceFallbackTokenizer:
            return WhitespaceFallbackTokenizer()

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def _fake_dense(*_a: object, **_kw: object) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=c_id,
                doc_id=d_id,
                tenant_id="global_public",
                access_role="public",
                source_type="gdelt_event",
                title="Hamburg Notice",
                text=span_txt,
                cosine_similarity=0.92,
            )
        ]

    class _FakeConn:
        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    async def _fake_connect(*_a: object, **_kw: object) -> _FakeConn:
        return _FakeConn()

    monkeypatch.setattr("gdelt_intel.pipelines.naive.dense_retrieve", _fake_dense)
    monkeypatch.setattr("evals.run_eval.psycopg.AsyncConnection.connect", _fake_connect)

    gen_llm = FakeLLM(
        text_responses=[
            f"Hamburg resumed port operations [{c_id}].",
            "CANNOT_ANSWER: No authorized restricted Beta Bank documents exist.",
        ]
    )
    judge_llm = FakeLLM(
        structured_responses=[
            FaithfulnessOutput(supported=True, unsupported_claims=[], reason="Grounded."),
            CorrectnessOutput(correct=True, reason="Matches claim."),
        ]
    )

    from gdelt_intel.config import Settings

    settings = Settings(_env_file=None, eval_llm_cache=False)
    report = await run_evaluation(
        settings=settings,
        split="dev",
        snapshot_id="snap_20261209",
        dataset_dir=ds_dir,
        results_dir=tmp_path / "results",
        judge_validation_path=jv_path,
        embedder=_DummyEmbed(),
        gen_llm=gen_llm,
        judge_llm=judge_llm,
    )
    assert report.metrics.recall_at_5 == 1.0
    assert report.metrics.citation_validity == 1.0
    assert report.metrics.faithfulness_observed == 1.0
    assert report.metrics.rbac_leak_count == 0
    _ = SimpleNamespace(report=report)


@pytest.mark.unit
async def test_metrics_rows_excluded_from_retrieval_scores_but_kept_in_correctness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SQL-aggregate `metrics` items must be omitted from retrieval metrics (recall@k/nDCG/Hit)."""
    from evals.run_eval import compute_paired_comparison
    from evals.schemas import (
        ANSWERABLE_CATEGORIES,
        RETRIEVAL_SCORED_CATEGORIES,
        PerQueryRecord,
        TypedGoldAnswer,
    )

    from gdelt_intel.config import Settings

    assert "metrics" in ANSWERABLE_CATEGORIES
    assert "metrics" not in RETRIEVAL_SCORED_CATEGORIES

    ds_dir = tmp_path / "ds_metrics"
    ds_dir.mkdir()
    fact_doc = uuid.uuid4()
    fact_chunk = uuid.uuid4()
    fact_span = "Port operations resumed cleanly in Hamburg on December 8."
    metrics_docs = [uuid.uuid4() for _ in range(40)]
    metrics_spans = [
        GoldSpan(doc_id=did, text=f"Cluster {idx} occurred on 2026-12-16 in US.")
        for idx, did in enumerate(metrics_docs)
    ]

    items = [
        GoldenItem(
            qid="test_fact_1",
            split="test",
            category="factual",
            question="Which port resumed operations in early December?",
            auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
            gold_doc_ids=[fact_doc],
            gold_spans=[GoldSpan(doc_id=fact_doc, text=fact_span)],
            expected_claims=["Hamburg port resumed operations"],
            expected_behavior="answer",
            created_by="test",
        ),
        GoldenItem(
            qid="test_metrics_1",
            split="test",
            category="metrics",
            question=(
                "Using event metrics between 2026-12-15 and 2026-12-24, "
                "how many clustered events occurred in US under CAMEO root code 04?"
            ),
            auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
            gold_doc_ids=metrics_docs,
            gold_spans=metrics_spans,
            expected_claims=["Count=40 clustered events for US root 04."],
            expected_behavior="answer",
            gold_answer=TypedGoldAnswer(value_type="number", value=40, unit="events"),
            created_by="test",
        ),
    ]
    (ds_dir / "test.jsonl").write_text(
        "\n".join(it.model_dump_json() for it in items) + "\n", encoding="utf-8"
    )

    class _DummyEmbed:
        model_name = "dummy"
        dim = 4

        def get_tokenizer(self) -> WhitespaceFallbackTokenizer:
            return WhitespaceFallbackTokenizer()

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def _fake_dense(*_a: object, **_kw: object) -> list[RetrievedChunk]:
        # Always returns only the factual chunk — 0 overlap with the 40 metrics docs!
        return [
            RetrievedChunk(
                chunk_id=fact_chunk,
                doc_id=fact_doc,
                tenant_id="global_public",
                access_role="public",
                source_type="gdelt_event",
                title="Hamburg Notice",
                text=fact_span,
                cosine_similarity=0.92,
            )
        ]

    class _FakeConn:
        async def __aenter__(self) -> _FakeConn:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    async def _fake_connect(*_a: object, **_kw: object) -> _FakeConn:
        return _FakeConn()

    monkeypatch.setattr("gdelt_intel.pipelines.naive.dense_retrieve", _fake_dense)
    monkeypatch.setattr("evals.run_eval.psycopg.AsyncConnection.connect", _fake_connect)

    gen_llm = FakeLLM(
        text_responses=[
            f"Hamburg resumed port operations [{fact_chunk}].",
            f"There were 40 clustered events [{fact_chunk}].",
        ]
    )
    judge_llm = FakeLLM(
        structured_responses=[
            FaithfulnessOutput(supported=True, unsupported_claims=[], reason="Grounded."),
            CorrectnessOutput(correct=True, reason="Matches claim."),
            FaithfulnessOutput(supported=True, unsupported_claims=[], reason="Grounded."),
            CorrectnessOutput(correct=False, reason="Wrong total."),
        ]
    )

    settings = Settings(_env_file=None, eval_llm_cache=False)
    results_dir = tmp_path / "results_metrics"
    report = await run_evaluation(
        settings=settings,
        split="test",
        snapshot_id="snap_v21",
        dataset_dir=ds_dir,
        results_dir=results_dir,
        judge_validation_path=tmp_path / "missing.json",
        embedder=_DummyEmbed(),
        gen_llm=gen_llm,
        judge_llm=judge_llm,
    )

    # Headline retrieval scores must come strictly from `factual` (1.0), excluding `metrics`.
    assert report.metrics.recall_at_5 == 1.0
    assert report.metrics.recall_at_20 == 1.0
    assert report.metrics.hit_at_5 == 1.0
    assert report.metrics.mrr_at_10 == 1.0
    assert report.metrics.ndcg_at_10 == 1.0
    assert report.metrics.context_precision_at_5 == 1.0
    # Correctness & faithfulness still include `metrics` (1/2 correct = 0.5, 2/2 faithful = 1.0).
    assert report.metrics.answer_correctness == 0.5
    assert report.metrics.faithfulness_observed == 1.0

    # `by_category["metrics"]` omits retrieval keys while keeping correctness & faithfulness.
    m_cat = report.by_category["metrics"]
    for ret_key in ("recall_at_5", "hit_at_5", "mrr_at_10", "ndcg_at_10", "per_hop_recall_at_5"):
        assert ret_key not in m_cat
    assert m_cat["answer_correctness"] == 0.0
    assert m_cat["faithfulness_observed"] == 1.0

    # Per-query record for `metrics` has None for all retrieval scores.
    pq_path = results_dir / "per_query" / f"{report.run_id}.jsonl"
    pq_rows = [
        PerQueryRecord.model_validate_json(line)
        for line in pq_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    m_rec = next(r for r in pq_rows if r.category == "metrics")
    assert m_rec.recall_at_5 is None
    assert m_rec.hit_at_5 is None
    assert m_rec.mrr_at_10 is None
    assert m_rec.ndcg_at_10 is None
    assert m_rec.context_precision_at_5 is None
    assert m_rec.per_hop_recall_at_5 is None
    assert "recall_at_20_val" not in m_rec.stage_latency_ms

    # Paired comparison excludes `metrics` from retrieval deltas (`matched_retrieval_n == 1`).
    paired = compute_paired_comparison(pq_path, pq_rows)
    assert paired["matched_answerable_n"] == 2
    assert paired["matched_retrieval_n"] == 1
    assert paired["recall_at_5_delta"] == 0.0
