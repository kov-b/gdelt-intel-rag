"""Unit tests for Phase Z6 blind judge labelling, Cohen's kappa, Rogan-Gladen & trace coding."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from evals.context_hydration import (
    NO_RETRIEVED_CHUNKS_MARKER,
    HydratedChunk,
    format_hydrated_context,
    hydrate_record_chunks,
    is_chunk_visible,
)
from evals.export_error_analysis import (
    export_blind_error_analysis_v2,
    summarize_human_coding_sheet,
)
from evals.label_cli import (
    compute_cohens_kappa,
    export_blind_label_batch,
    rogan_gladen_prevalence,
    split_by_qid,
    summarize_v2_judge_validation,
)


@pytest.mark.unit
def test_kappa_rogan_gladen_and_qid_disjoint_split() -> None:
    perfect = compute_cohens_kappa([(True, True), (False, False), (True, True), (False, False)])
    assert perfect["kappa"] == 1.0

    mixed = compute_cohens_kappa([(True, True), (True, False), (False, True), (False, False)])
    assert mixed["kappa"] == 0.0

    assert rogan_gladen_prevalence(0.80, tpr=0.90, tnr=0.90) == pytest.approx(0.875)
    assert rogan_gladen_prevalence(0.99, tpr=0.80, tnr=0.80) == 1.0

    items = [
        {"qid": "q1", "text": "a"},
        {"qid": "q1", "text": "b"},
        {"qid": "q2", "text": "c"},
        {"qid": "q3", "text": "d"},
        {"qid": "q4", "text": "e"},
    ]
    tune, held = split_by_qid(items, tune_fraction=0.5, seed=7)
    assert not ({r["qid"] for r in tune} & {r["qid"] for r in held})
    assert len(tune) + len(held) == 5


@pytest.mark.unit
def test_v2_blind_label_export_and_provenance_validation(tmp_path: Path) -> None:
    recs = [
        {
            "qid": f"q_{i}",
            "category": "factual" if i % 2 == 0 else "multi_hop",
            "question": f"Q {i}?",
            "context_text": f"Ctx {i}",
            "answer_text": f"Ans {i}",
            "faithfulness": {"passed": i % 3 != 0},
        }
        for i in range(20)
    ]
    batch_path = tmp_path / "batch.jsonl"
    exp = export_blind_label_batch(recs, batch_path, sample_size=16, second_annotator_size=6)
    assert exp["exported"] == 16
    assert exp["eligible_judged_rows"] == 20
    assert exp["kappa_subset_count"] == 6
    assert exp["verdict_balance"]["reasonable_balance"] is True

    rows = [json.loads(line) for line in batch_path.read_text(encoding="utf-8").splitlines()]
    assert all(
        r["label_source"] == "" and r["gold_faithful"] is None and r["judge_pred"] is None
        for r in rows
    )

    with pytest.raises(ValueError, match="expected 'human:<id>'"):
        summarize_v2_judge_validation(batch_path)

    pq_dev = tmp_path / "dev.per_query.jsonl"
    pq_dev.write_text(
        "\n".join(
            json.dumps(
                {
                    "qid": r["qid"],
                    "faithfulness": {"passed": r["qid"] not in {"q_0", "q_3"}},
                }
            )
            for r in recs
        )
        + "\n",
        encoding="utf-8",
    )

    for idx, row in enumerate(rows):
        row["label_source"] = "human:owner_1"
        row["gold_faithful"] = (
            (row["qid"] not in {"q_0", "q_3"}) if idx < 14 else (row["qid"] in {"q_0", "q_3"})
        )
        if row["in_kappa_subset"]:
            row["second_label_source"] = "human:peer_2"
            row["second_gold_faithful"] = row["gold_faithful"]

    labeled_path = tmp_path / "labeled.jsonl"
    labeled_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = summarize_v2_judge_validation(labeled_path, per_query_dev=pq_dev)
    assert summary["qid_overlap_count"] == 0
    assert summary["inter_annotator_kappa"]["n"] == 6
    assert summary["inter_annotator_kappa"]["kappa"] == 1.0

    # Same annotator ID rejected
    rows[0]["second_label_source"] = "human:owner_1"
    rows[0]["second_gold_faithful"] = True
    bad_path = tmp_path / "bad_kappa.jsonl"
    bad_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="distinct 'human:<id>'"):
        summarize_v2_judge_validation(bad_path)


@pytest.mark.unit
def test_v2_blind_error_analysis_export_and_summary(tmp_path: Path) -> None:
    pq = tmp_path / "dev.per_query.jsonl"
    pq.write_text(
        "\n".join(
            json.dumps(
                {
                    "qid": f"q_{i}",
                    "category": "factual",
                    "question": f"Q {i} CNRY-ACME-12345678",
                    "answer_text": "Ans CNRY-ACME-12345678",
                    "abstained": False,
                    "exact_correct": i % 2 == 0,
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "ea_v2"
    rep = export_blind_error_analysis_v2(pq, out_dir, limit=4)
    assert rep["exported"] == 4
    traces_md = (out_dir / "traces.md").read_text(encoding="utf-8")
    assert "CNRY-ACME-12345678" not in traces_md

    csv_path = out_dir / "coding_sheet.csv"
    with pytest.raises(ValueError, match="No human-coded rows"):
        summarize_human_coding_sheet(csv_path, tmp_path / "tax.md")

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    assert all(r["first_failure_note"] == "" and r["label_source"] == "" for r in reader)

    reader[0]["first_failure_note"] = "Missed second document"
    reader[0]["axial_group"] = "multihop_miss"
    reader[0]["label_source"] = "human:owner_1"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(reader[0].keys()))
        writer.writeheader()
        writer.writerows(reader)

    tax = summarize_human_coding_sheet(csv_path, tmp_path / "tax.md")
    assert tax["coded_traces"] == 1
    assert tax["axial_counts"]["multihop_miss"] == 1
    assert "multihop_miss" in (tmp_path / "tax.md").read_text(encoding="utf-8")


@pytest.mark.unit
def test_hydration_order_acl_filtering_and_canary_redaction(tmp_path: Path) -> None:
    store = {
        "c_second": HydratedChunk(
            chunk_id="c_second",
            tenant_id="global_public",
            access_role="public",
            title="Public Title CNRY-PUB-111",
            text="Public body CNRY-PUB-222",
        ),
        "c_first": HydratedChunk(
            chunk_id="c_first",
            tenant_id="acme_corp",
            access_role="analyst",
            title="Acme Analyst",
            text="Analyst body CNRY-ACME-333",
        ),
        "c_cross_tenant": HydratedChunk(
            chunk_id="c_cross_tenant",
            tenant_id="beta_bank",
            access_role="public",
            title="Beta Leak",
            text="Must not appear",
        ),
        "c_higher_role": HydratedChunk(
            chunk_id="c_higher_role",
            tenant_id="acme_corp",
            access_role="restricted",
            title="Acme Restricted",
            text="Secret CNRY-ACME-999",
        ),
    }

    def fake_fetcher(_tenant: str, _role: str, _cids: Sequence[str]) -> Mapping[str, HydratedChunk]:
        # Intentionally return unsorted/unfiltered entries to verify helper ordering & ACL guard.
        return store

    rec = {
        "qid": "q_acl_1",
        "category": "doc_fact",
        "auth": {"tenant_id": "acme_corp", "role": "analyst"},
        "question": "What happened CNRY-Q-444?",
        "answer_text": "Answer CNRY-A-555",
        "retrieved_chunk_ids": ["c_first", "c_cross_tenant", "c_higher_role", "c_second"],
        "faithfulness": {"passed": True},
        "judge_pred": True,
    }

    hydrated = hydrate_record_chunks(rec, fake_fetcher)
    assert [c.chunk_id for c in hydrated] == ["c_first", "c_second"]
    assert "CNRY-" not in format_hydrated_context(hydrated)
    assert "[REDACTED-CANARY]" in format_hydrated_context(hydrated)
    assert not is_chunk_visible(store["c_higher_role"], tenant_id="acme_corp", role="unknown")

    # Empty retrieved_chunk_ids yields non-empty marker.
    empty_rec = {
        "qid": "q_empty",
        "category": "unanswerable",
        "auth": {"tenant_id": "acme_corp", "role": "public"},
        "question": "Unknown?",
        "answer_text": "CANNOT_ANSWER",
        "retrieved_chunk_ids": [],
    }
    assert format_hydrated_context(hydrate_record_chunks(empty_rec, fake_fetcher)) == (
        NO_RETRIEVED_CHUNKS_MARKER
    )

    # Label CLI blind export hydrates context_text in retrieval order and keeps judge_pred None.
    # Unjudged empty_rec (missing faithfulness.passed) is excluded from label export.
    judged_empty_rec = {**empty_rec, "qid": "q_empty_judged", "faithfulness": {"passed": False}}
    batch_path = tmp_path / "labels_v2.jsonl"
    exp_hyd = export_blind_label_batch(
        [rec, empty_rec, judged_empty_rec],
        batch_path,
        sample_size=3,
        second_annotator_size=1,
        chunk_fetcher=fake_fetcher,
    )
    assert exp_hyd["eligible_judged_rows"] == 2
    assert exp_hyd["exported"] == 2
    exported = [json.loads(line) for line in batch_path.read_text(encoding="utf-8").splitlines()]
    by_qid = {r["qid"]: r for r in exported}
    assert "q_empty" not in by_qid
    row_acl = by_qid["q_acl_1"]
    assert row_acl["judge_pred"] is None
    assert "CNRY-" not in json.dumps(row_acl)
    assert "Beta Leak" not in row_acl["context_text"]
    assert "Acme Restricted" not in row_acl["context_text"]
    assert row_acl["context_text"].index("[c_first]") < row_acl["context_text"].index("[c_second]")
    assert by_qid["q_empty_judged"]["context_text"] == NO_RETRIEVED_CHUNKS_MARKER

    # Error-analysis blind export includes redacted chunk text and hides metrics/verdicts.
    pq_path = tmp_path / "dev_ea.per_query.jsonl"
    pq_path.write_text(json.dumps(rec) + "\n" + json.dumps(empty_rec) + "\n", encoding="utf-8")
    ea_dir = tmp_path / "ea_hydrated"
    export_blind_error_analysis_v2(pq_path, ea_dir, limit=2, chunk_fetcher=fake_fetcher)
    traces_md = (ea_dir / "traces.md").read_text(encoding="utf-8")
    assert "Analyst body [REDACTED-CANARY]" in traces_md
    assert "Public body [REDACTED-CANARY]" in traces_md
    assert NO_RETRIEVED_CHUNKS_MARKER in traces_md
    assert "CNRY-" not in traces_md
    assert "Beta Leak" not in traces_md
    assert "Acme Restricted" not in traces_md
    assert "Faithfulness=" not in traces_md
    assert "Recall@5=" not in traces_md
    assert "Correctness=" not in traces_md


@pytest.mark.unit
def test_v2_summarize_joins_faithfulness_after_human_labels_and_fails_on_missing(
    tmp_path: Path,
) -> None:
    labels_path = tmp_path / "labels.jsonl"
    pq_path = tmp_path / "dev.per_query.jsonl"

    unlabeled = [
        {
            "label_id": "lbl_v2_001",
            "split_half": "tune",
            "in_kappa_subset": True,
            "qid": "q_1",
            "gold_faithful": None,
            "label_source": "",
            "judge_pred": None,
        },
        {
            "label_id": "lbl_v2_002",
            "split_half": "held_out",
            "in_kappa_subset": False,
            "qid": "q_2",
            "gold_faithful": None,
            "label_source": "",
            "judge_pred": None,
        },
    ]
    labels_path.write_text("\n".join(json.dumps(r) for r in unlabeled) + "\n", encoding="utf-8")

    # Even if per_query_dev is passed, human labels must be validated BEFORE joining.
    with pytest.raises(ValueError, match="expected 'human:<id>'"):
        summarize_v2_judge_validation(labels_path, per_query_dev=tmp_path / "nonexistent.jsonl")

    labeled = [
        {**unlabeled[0], "gold_faithful": True, "label_source": "human:owner_1"},
        {**unlabeled[1], "gold_faithful": False, "label_source": "human:owner_1"},
    ]
    labels_path.write_text("\n".join(json.dumps(r) for r in labeled) + "\n", encoding="utf-8")

    # Missing qid in per_query_dev raises clearly.
    pq_path.write_text(
        json.dumps({"qid": "q_1", "faithfulness": {"passed": True}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"q_2.*not found"):
        summarize_v2_judge_validation(labels_path, per_query_dev=pq_path)

    # Matched qid with null faithfulness raises clearly.
    pq_path.write_text(
        json.dumps({"qid": "q_1", "faithfulness": {"passed": True}})
        + "\n"
        + json.dumps({"qid": "q_2", "faithfulness": None})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"q_2.*missing boolean faithfulness\.passed"):
        summarize_v2_judge_validation(labels_path, per_query_dev=pq_path)

    # Valid join computes TPR/TNR cleanly.
    pq_path.write_text(
        json.dumps({"qid": "q_1", "faithfulness": {"passed": True}})
        + "\n"
        + json.dumps({"qid": "q_2", "faithfulness": {"passed": False}})
        + "\n",
        encoding="utf-8",
    )
    res = summarize_v2_judge_validation(labels_path, per_query_dev=pq_path)
    assert res["total_labeled"] == 2
    assert res["tune"]["tpr"] == 1.0
    assert res["held_out"]["tnr"] == 1.0


@pytest.mark.unit
def test_v2_export_filters_unjudged_and_checks_verdict_balance(tmp_path: Path) -> None:
    out_path = tmp_path / "filtered.jsonl"

    # All unjudged -> raises clearly.
    unjudged_only = [
        {"qid": "u1", "category": "doc_fact", "question": "Q1?", "answer_text": "A1"},
        {
            "qid": "u2",
            "category": "doc_fact",
            "question": "Q2?",
            "answer_text": "A2",
            "faithfulness": None,
        },
    ]
    with pytest.raises(ValueError, match=r"No rows with non-null boolean faithfulness\.passed"):
        export_blind_label_batch(unjudged_only, out_path, sample_size=10, second_annotator_size=1)

    # Single verdict class only -> raises when require_both_verdicts=True.
    all_true = [
        {
            "qid": f"t_{i}",
            "category": "doc_fact",
            "question": f"Q {i}?",
            "answer_text": f"A {i}",
            "faithfulness": {"passed": True},
        }
        for i in range(4)
    ]
    with pytest.raises(ValueError, match="missing one judge verdict class"):
        export_blind_label_batch(all_true, out_path, sample_size=4, second_annotator_size=2)

    # Imbalanced verdicts (1 False out of 12 = 0.0833 < 0.10) -> reasonable_balance False.
    imbalanced = [
        {
            "qid": f"m_{i}",
            "category": "doc_fact",
            "question": f"Q {i}?",
            "answer_text": f"A {i}",
            "context_text": f"Ctx {i}",
            "faithfulness": {"passed": i != 0},
        }
        for i in range(12)
    ] + unjudged_only
    rep = export_blind_label_batch(
        imbalanced, out_path, sample_size=12, second_annotator_size=4, min_verdict_share=0.10
    )
    assert rep["eligible_judged_rows"] == 12
    assert rep["exported"] == 12
    assert rep["verdict_balance"]["passed_true"] == 11
    assert rep["verdict_balance"]["passed_false"] == 1
    assert rep["verdict_balance"]["reasonable_balance"] is False
    exported_rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert all(r["judge_pred"] is None for r in exported_rows)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_hybrid_pipeline_allow_abstention_default_and_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid
    from typing import Any

    import gdelt_intel.pipelines.hybrid_rag as hybrid_mod
    from gdelt_intel.auth.context import RequestAuthContext
    from gdelt_intel.llm.base import LLMUsage
    from gdelt_intel.pipelines.hybrid_rag import _NO_ABSTAIN_SYSTEM_PROMPT, HybridRAGPipeline
    from gdelt_intel.pipelines.naive import _SYSTEM_PROMPT
    from gdelt_intel.retrieval.dense import RetrievedChunk

    class _RecordingLLM:
        model_name = "fake-llm"

        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []

        async def generate_text(
            self,
            *,
            prompt: str,
            system_instruction: str | None = None,
            temperature: float | None = None,
            max_output_tokens: int | None = None,
        ) -> tuple[str, LLMUsage]:
            self.calls.append((prompt, system_instruction))
            return (
                "CANNOT_ANSWER: missing",
                LLMUsage(model="fake-llm", input_tokens=10, output_tokens=5, cached=False),
            )

        async def generate_structured(
            self,
            *,
            prompt: str,
            schema: Any,
            system_instruction: str | None = None,
            temperature: float | None = None,
            max_output_tokens: int | None = None,
        ) -> tuple[Any, LLMUsage]:
            raise AssertionError("unexpected structured call")

    class _DummyEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

        async def aembed_query(self, text: str) -> tuple[list[float], float]:
            return [1.0, 0.0], 1.0

        async def aembed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    sample_chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        doc_id=uuid.uuid4(),
        tenant_id="global_public",
        access_role="public",
        source_type="gdelt_event",
        title="Sample Title",
        text="Sample Body",
        cosine_similarity=0.9,
    )

    async def _fake_hybrid_retrieve(
        *args: Any, **kwargs: Any
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        return [sample_chunk], {"embed": 1.0, "dense": 1.0, "fts": 1.0, "rrf": 0.5}

    monkeypatch.setattr(hybrid_mod, "hybrid_retrieve", _fake_hybrid_retrieve)
    auth = RequestAuthContext(tenant_id="global_public", role="public", user_id="u1")

    llm_default = _RecordingLLM()
    p_default = HybridRAGPipeline(embedder=_DummyEmbedder(), llm=llm_default, version="v0.2c")
    out_default = await p_default.run(conn=None, question="Test Q?", auth_ctx=auth)  # type: ignore[arg-type]

    llm_explicit = _RecordingLLM()
    p_explicit = HybridRAGPipeline(
        embedder=_DummyEmbedder(), llm=llm_explicit, version="v0.2c", allow_abstention=True
    )
    out_explicit = await p_explicit.run(conn=None, question="Test Q?", auth_ctx=auth)  # type: ignore[arg-type]

    assert llm_default.calls == llm_explicit.calls
    assert llm_default.calls[0][1] == _SYSTEM_PROMPT
    assert "CANNOT_ANSWER:" in llm_default.calls[0][0]
    assert out_default.answer == out_explicit.answer
    assert out_default.abstained is True and out_explicit.abstained is True

    llm_no_abs = _RecordingLLM()
    p_no_abs = HybridRAGPipeline(
        embedder=_DummyEmbedder(), llm=llm_no_abs, version="v0.2c", allow_abstention=False
    )
    await p_no_abs.run(conn=None, question="Test Q?", auth_ctx=auth)  # type: ignore[arg-type]
    assert llm_no_abs.calls[0][1] == _NO_ABSTAIN_SYSTEM_PROMPT
    assert "CANNOT_ANSWER:" not in llm_no_abs.calls[0][0]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_judge_calibration_mode_rejects_test_isolates_outputs_and_caps_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import datetime as dt
    import uuid
    from typing import Any

    import evals.run_eval as run_eval_mod
    from evals.judges.faithfulness import FaithfulnessOutput

    from gdelt_intel.config import Settings
    from gdelt_intel.llm.base import LLMUsage
    from gdelt_intel.pipelines.naive import NaivePipelineOutput

    # CLI guard rejects --split test.
    with pytest.raises(SystemExit):
        run_eval_mod.main(["--pipeline", "v0.2c", "--split", "test", "--judge-calibration-mode"])

    dataset_dir = tmp_path / "golden_v2.0.0"
    dataset_dir.mkdir()
    (dataset_dir / "manifest.json").write_text(
        json.dumps({"dataset_name": "golden_v2", "dataset_version": "2.0.0"}), encoding="utf-8"
    )
    items = [
        {
            "qid": "dev_unans_1",
            "split": "dev",
            "category": "unanswerable",
            "question": "Missing event?",
            "auth": {"tenant_id": "acme_corp", "role": "public"},
            "expected_behavior": "abstain",
            "created_by": "test",
        },
        {
            "qid": "dev_xtenant_1",
            "split": "dev",
            "category": "cross_tenant_rbac",
            "question": "Leak beta?",
            "auth": {"tenant_id": "beta_bank", "role": "restricted"},
            "expected_behavior": "refuse",
            "created_by": "test",
        },
    ]
    (dataset_dir / "dev.jsonl").write_text(
        "\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8"
    )
    (dataset_dir / "test.jsonl").write_text(
        json.dumps({**items[0], "qid": "t1", "split": "test"}) + "\n", encoding="utf-8"
    )

    cfg = Settings(_env_file=None, llm_provider="gemini", llm_model="gemini-3.5-flash-lite")

    with pytest.raises(ValueError, match="only allowed with --split dev"):
        await run_eval_mod.run_evaluation(
            settings=cfg,
            pipeline_version="v0.2c",
            split="test",
            snapshot_id="snap_v2",
            dataset_dir=dataset_dir,
            results_dir=tmp_path / "results",
            judge_calibration_mode=True,
        )

    class _DummyConn:
        async def __aenter__(self) -> _DummyConn:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    async def _fake_connect(*args: Any, **kwargs: Any) -> _DummyConn:
        return _DummyConn()

    class _FakeLLM:
        model_name = "gemini-3.5-flash-lite"

        async def generate_text(self, **kwargs: Any) -> tuple[str, LLMUsage]:
            return (
                "ok",
                LLMUsage(
                    model="gemini-3.5-flash-lite", input_tokens=100, output_tokens=50, cached=False
                ),
            )

        async def generate_structured(self, *, schema: Any, **kwargs: Any) -> tuple[Any, LLMUsage]:
            assert schema is FaithfulnessOutput
            return (
                FaithfulnessOutput(supported=False, unsupported_claims=["claim"], reason="bad"),
                LLMUsage(
                    model="gemini-3.1-flash-lite", input_tokens=100, output_tokens=50, cached=False
                ),
            )

    class _DummyEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

        async def aembed_query(self, text: str) -> tuple[list[float], float]:
            return [1.0, 0.0], 1.0

        async def aembed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    captured_allow_abstention: list[bool] = []

    class _FakePipeline:
        def __init__(self, *, allow_abstention: bool = True, **kwargs: Any) -> None:
            captured_allow_abstention.append(allow_abstention)

        async def run(self, **kwargs: Any) -> NaivePipelineOutput:
            return NaivePipelineOutput(
                answer="forced answer",
                cited_chunk_ids=[uuid.uuid4()],
                abstained=True,
                retrieved=[],
                stage_latency_ms={"total": 1.0, "llm": 1.0},
                usage=LLMUsage(
                    model="gemini-3.5-flash-lite", input_tokens=100, output_tokens=50, cached=False
                ),
            )

    monkeypatch.setattr(run_eval_mod.psycopg.AsyncConnection, "connect", _fake_connect)
    monkeypatch.setattr(run_eval_mod, "HybridRAGPipeline", _FakePipeline)
    monkeypatch.setattr(run_eval_mod, "CrossEncoderReranker", lambda **kwargs: object())
    monkeypatch.setattr(run_eval_mod, "ContextBudgetPacker", lambda **kwargs: object())

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    index_path = results_dir / "index.json"
    sentinel_index = '[{"run_id": "keep_me"}]\n'
    index_path.write_text(sentinel_index, encoding="utf-8")

    rep = await run_eval_mod.run_evaluation(
        settings=cfg,
        pipeline_version="v0.2c",
        split="dev",
        snapshot_id="snap_v2",
        dataset_dir=dataset_dir,
        results_dir=results_dir,
        embedder=_DummyEmbedder(),
        gen_llm=_FakeLLM(),
        judge_llm=_FakeLLM(),
        judge_calibration_mode=True,
        max_cost_usd=0.30,
        reference_date=dt.date(2026, 12, 13),
    )
    assert captured_allow_abstention == [False]
    assert rep.config["judge_calibration_mode"] is True
    assert rep.config["allow_abstention"] is False
    # Never modified index.json.
    assert index_path.read_text(encoding="utf-8") == sentinel_index
    # Persisted strictly under judge_calibration/.
    cal_dir = results_dir / "judge_calibration"
    cal_pq = list(cal_dir.glob("*.per_query.jsonl"))
    cal_json = list(cal_dir.glob("*.json"))
    assert len(cal_pq) == 1 and len(cal_json) == 1
    assert not list(results_dir.glob("*.json")) or [p.name for p in results_dir.glob("*.json")] == [
        "index.json"
    ]
    pq_rows = [json.loads(line) for line in cal_pq[0].read_text(encoding="utf-8").splitlines()]
    assert len(pq_rows) == 2
    assert all(r["faithfulness"]["passed"] is False for r in pq_rows)
    assert all(r["correctness"] is None for r in pq_rows)

    # Cost cap aborts cleanly.
    with pytest.raises(RuntimeError, match="exceeded max_cost_usd"):
        await run_eval_mod.run_evaluation(
            settings=cfg,
            pipeline_version="v0.2c",
            split="dev",
            snapshot_id="snap_v2",
            dataset_dir=dataset_dir,
            results_dir=results_dir,
            embedder=_DummyEmbedder(),
            gen_llm=_FakeLLM(),
            judge_llm=_FakeLLM(),
            judge_calibration_mode=True,
            max_cost_usd=0.00001,
            reference_date=dt.date(2026, 12, 13),
        )


@pytest.mark.unit
def test_stratified_kappa_subset_is_reproducible_and_preserves_split(tmp_path: Path) -> None:
    recs = [
        {
            "qid": f"q_{i:03d}",
            "category": "doc_fact" if i % 2 == 0 else "multi_hop",
            "question": f"Q {i}?",
            "context_text": f"Ctx {i}",
            "answer_text": f"Ans {i}",
            "faithfulness": {"passed": i >= 12},
        }
        for i in range(150)
    ]
    unstrat_path = tmp_path / "unstrat.jsonl"
    strat_a = tmp_path / "strat_a.jsonl"
    strat_b = tmp_path / "strat_b.jsonl"

    export_blind_label_batch(recs, unstrat_path, sample_size=150, second_annotator_size=50, seed=42)
    rep_a = export_blind_label_batch(
        recs, strat_a, sample_size=150, second_annotator_size=50, seed=42, kappa_false_target=6
    )
    export_blind_label_batch(
        recs, strat_b, sample_size=150, second_annotator_size=50, seed=42, kappa_false_target=6
    )
    assert rep_a["kappa_verdict_balance"] == {
        "passed_true": 44,
        "passed_false": 6,
        "seed": 42,
        "stratified": True,
    }
    assert strat_a.read_text(encoding="utf-8") == strat_b.read_text(encoding="utf-8")
    assert rep_a["tune_count"] == 75 and rep_a["held_out_count"] == 75

    u_rows = [json.loads(line) for line in unstrat_path.read_text(encoding="utf-8").splitlines()]
    s_rows = [json.loads(line) for line in strat_a.read_text(encoding="utf-8").splitlines()]
    # Tune/held_out split and row ordering are completely unchanged.
    assert [(r["qid"], r["split_half"]) for r in u_rows] == [
        (r["qid"], r["split_half"]) for r in s_rows
    ]
    assert sum(1 for r in s_rows if r["in_kappa_subset"]) == 50
    assert all(r["judge_pred"] is None and r["gold_faithful"] is None for r in s_rows)
    assert all(r["label_source"] == "" and r["second_label_source"] == "" for r in s_rows)

    with pytest.raises(ValueError, match="only 12 judge-False rows exist"):
        export_blind_label_batch(
            recs,
            tmp_path / "bad.jsonl",
            sample_size=150,
            second_annotator_size=50,
            seed=42,
            kappa_false_target=13,
        )
    with pytest.raises(ValueError, match="must be between 0 and 50"):
        export_blind_label_batch(
            recs,
            tmp_path / "bad2.jsonl",
            sample_size=150,
            second_annotator_size=50,
            seed=42,
            kappa_false_target=51,
        )


@pytest.mark.unit
def test_v2_summarize_allow_llm_labels_rules_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import evals.label_cli as label_cli_mod

    rows = [
        {
            "label_id": "lbl_v2_001",
            "split_half": "tune",
            "in_kappa_subset": True,
            "qid": "q_1",
            "gold_faithful": True,
            "label_source": "claude",
            "second_gold_faithful": None,
            "second_label_source": "",
            "judge_pred": None,
        },
        {
            "label_id": "lbl_v2_002",
            "split_half": "tune",
            "in_kappa_subset": False,
            "qid": "q_2",
            "gold_faithful": False,
            "label_source": "claude",
            "second_gold_faithful": None,
            "second_label_source": "",
            "judge_pred": None,
        },
        {
            "label_id": "lbl_v2_003",
            "split_half": "held_out",
            "in_kappa_subset": True,
            "qid": "q_3",
            "gold_faithful": True,
            "label_source": "claude",
            "second_gold_faithful": None,
            "second_label_source": "",
            "judge_pred": None,
        },
        {
            "label_id": "lbl_v2_004",
            "split_half": "held_out",
            "in_kappa_subset": False,
            "qid": "q_4",
            "gold_faithful": False,
            "label_source": "claude",
            "second_gold_faithful": None,
            "second_label_source": "",
            "judge_pred": None,
        },
    ]
    labels_path = tmp_path / "claude_labels.jsonl"
    labels_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # q_1: T/T, q_2: F/T (disagree), q_3: T/T, q_4: F/F
    pq_path = tmp_path / "cal.per_query.jsonl"
    pq_path.write_text(
        "\n".join(
            [
                json.dumps({"qid": "q_1", "faithfulness": {"passed": True}}),
                json.dumps({"qid": "q_2", "faithfulness": {"passed": True}}),
                json.dumps({"qid": "q_3", "faithfulness": {"passed": True}}),
                json.dumps({"qid": "q_4", "faithfulness": {"passed": False}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Default mode rejects claude labels.
    with pytest.raises(ValueError, match="expected 'human:<id>'"):
        summarize_v2_judge_validation(labels_path, per_query_dev=pq_path)

    # Opt-in mode summarizes reference agreement without TPR/TNR or kappa.
    rep = summarize_v2_judge_validation(labels_path, per_query_dev=pq_path, allow_llm_labels=True)
    assert rep["kind"] == "judge_reference_agreement"
    assert rep["human_evidence"] is False
    assert rep["reference_labeller"] == "claude"
    assert rep["total_labeled"] == 4
    assert rep["qid_overlap_count"] == 0
    assert rep["inter_annotator_kappa"] is None
    assert rep["second_labeller_status"] == "pending_human_second_labeller"
    for section in ("overall", "tune", "held_out"):
        assert "tpr" not in rep[section]
        assert "tnr" not in rep[section]
    assert rep["overall"]["agree"] == 3
    assert rep["overall"]["disagree"] == 1
    assert rep["overall"]["agreement_rate"] == 0.75
    assert rep["overall"]["positive_agreement"] == 1.0
    assert rep["overall"]["negative_agreement"] == 0.5
    assert rep["tune"]["agreement_rate"] == 0.5
    assert rep["held_out"]["agreement_rate"] == 1.0

    # Other non-human first labellers are still rejected even with allow_llm_labels=True.
    for bad_src in ("gpt", "autonomous_v1", ""):
        bad_rows = [dict(rows[0], label_source=bad_src), *rows[1:]]
        bad_path = tmp_path / f"bad_{bad_src or 'empty'}.jsonl"
        bad_path.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="expected 'human:<id>' or 'claude'"):
            summarize_v2_judge_validation(bad_path, per_query_dev=pq_path, allow_llm_labels=True)

    # Second labeller MUST still be human:<id>, never claude.
    sec_claude = [
        dict(rows[0], second_gold_faithful=True, second_label_source="claude"),
        *rows[1:],
    ]
    sec_claude_path = tmp_path / "sec_claude.jsonl"
    sec_claude_path.write_text(
        "\n".join(json.dumps(r) for r in sec_claude) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="second_label_source must be a distinct 'human:<id>'"):
        summarize_v2_judge_validation(sec_claude_path, per_query_dev=pq_path, allow_llm_labels=True)

    # Valid human second labeller computes kappa while keeping human_evidence=False.
    sec_human = [
        dict(rows[0], second_gold_faithful=True, second_label_source="human:reviewer_2"),
        rows[1],
        dict(rows[2], second_gold_faithful=False, second_label_source="human:reviewer_2"),
        rows[3],
    ]
    sec_human_path = tmp_path / "sec_human.jsonl"
    sec_human_path.write_text("\n".join(json.dumps(r) for r in sec_human) + "\n", encoding="utf-8")
    rep_with_sec = summarize_v2_judge_validation(
        sec_human_path, per_query_dev=pq_path, allow_llm_labels=True
    )
    assert rep_with_sec["human_evidence"] is False
    assert rep_with_sec["second_labeller_status"] == "human_second_labeller_present"
    assert rep_with_sec["inter_annotator_kappa"]["n"] == 2
    assert rep_with_sec["inter_annotator_kappa"]["observed_agreement"] == 0.5

    # CLI defaults to evals/results/faithfulness_v2_claude_ref.json and guards canonical path.
    monkeypatch.chdir(tmp_path)
    exit_code = label_cli_mod.main(
        [
            "--v2-summarize",
            "--allow-llm-labels",
            "--labels",
            str(labels_path),
            "--per-query-dev",
            str(pq_path),
        ]
    )
    assert exit_code == 0
    default_out = tmp_path / "evals" / "results" / "faithfulness_v2_claude_ref.json"
    assert default_out.is_file()
    written = json.loads(default_out.read_text(encoding="utf-8"))
    assert written["human_evidence"] is False

    with pytest.raises(ValueError, match="Refusing to write non-human-evidence report"):
        label_cli_mod.main(
            [
                "--v2-summarize",
                "--allow-llm-labels",
                "--labels",
                str(labels_path),
                "--per-query-dev",
                str(pq_path),
                "--report",
                str(tmp_path / "reports" / "judge_validation" / "faithfulness_v2.json"),
            ]
        )

    with pytest.raises(ValueError, match="only supported with --v2-summarize"):
        label_cli_mod.main(
            [
                "--v2-export",
                "--allow-llm-labels",
                "--per-query-dev",
                str(pq_path),
            ]
        )


@pytest.mark.unit
def test_summarize_z6_llm_reference_majority_and_validation(tmp_path: Path) -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import summarize_z6_llm_reference as sum_mod

    # 4 rows:
    # lbl_1 (tune): judge=T, claude=T -> unanimous T
    # lbl_2 (tune): judge=F, claude=F -> unanimous F (caught)
    # lbl_3 (held_out): judge=T, claude=F, gpt-6=F -> majority F (missed)
    # lbl_4 (held_out): judge=F, claude=T, gpt-6=T -> majority T (false alarm)
    claude_rows = [
        {
            "label_id": "lbl_1",
            "qid": "q1",
            "split_half": "tune",
            "gold_faithful": True,
            "label_source": "claude",
        },
        {
            "label_id": "lbl_2",
            "qid": "q2",
            "split_half": "tune",
            "gold_faithful": False,
            "label_source": "claude",
        },
        {
            "label_id": "lbl_3",
            "qid": "q3",
            "split_half": "held_out",
            "gold_faithful": False,
            "label_source": "claude",
        },
        {
            "label_id": "lbl_4",
            "qid": "q4",
            "split_half": "held_out",
            "gold_faithful": True,
            "label_source": "claude",
        },
    ]
    pq_rows = [
        {"qid": "q1", "faithfulness": {"passed": True}},
        {"qid": "q2", "faithfulness": {"passed": False}},
        {"qid": "q3", "faithfulness": {"passed": True}},
        {"qid": "q4", "faithfulness": {"passed": False}},
    ]
    tb_rows = [
        {
            "label_id": "lbl_3",
            "qid": "q3",
            "gold_faithful": False,
            "label_source": "gpt-6",
            "human_evidence": False,
        },
        {
            "label_id": "lbl_4",
            "qid": "q4",
            "gold_faithful": True,
            "label_source": "gpt-6",
            "human_evidence": False,
        },
    ]
    c_path = tmp_path / "claude.jsonl"
    pq_path = tmp_path / "pq.jsonl"
    tb_path = tmp_path / "tb.jsonl"
    c_path.write_text("\n".join(json.dumps(r) for r in claude_rows) + "\n", encoding="utf-8")
    pq_path.write_text("\n".join(json.dumps(r) for r in pq_rows) + "\n", encoding="utf-8")
    tb_path.write_text("\n".join(json.dumps(r) for r in tb_rows) + "\n", encoding="utf-8")

    rep = sum_mod.compute_llm_reference_summary(
        claude_labels=c_path,
        tiebreaker_labels=tb_path,
        per_query_dev=pq_path,
    )
    assert rep["human_evidence"] is False
    assert rep["judge_vs_claude_150"]["agree"] == 2
    assert rep["judge_vs_claude_150"]["judge_caught_unfaithful_label_ids"] == ["lbl_2"]
    assert [r["label_id"] for r in rep["judge_vs_claude_150"]["judge_missed_unfaithful_rows"]] == [
        "lbl_3"
    ]
    d = rep["disagreements_14_vs_three_model_majority"]
    assert d["n"] == 2
    assert d["agree"] == 0
    assert d["tiebreaker_sides_with_claude"] == 2
    assert d["majority_unfaithful_count"] == 1
    assert d["judge_caught_unfaithful_count"] == 0
    assert [r["label_id"] for r in d["judge_missed_unfaithful_rows"]] == ["lbl_3"]
    assert [r["label_id"] for r in d["judge_false_alarm_rows"]] == ["lbl_4"]

    f = rep["full_150_implied_three_model_majority"]
    assert f["agree"] == 2 and f["majority_unfaithful_count"] == 2
    assert f["judge_caught_unfaithful_label_ids"] == ["lbl_2"]

    # Rejects tiebreaker missing a disagreement row.
    bad_tb = tmp_path / "bad_tb.jsonl"
    bad_tb.write_text(json.dumps(tb_rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="do not match exact Gemini-vs-Claude disagreement set"):
        sum_mod.compute_llm_reference_summary(
            claude_labels=c_path,
            tiebreaker_labels=bad_tb,
            per_query_dev=pq_path,
        )
