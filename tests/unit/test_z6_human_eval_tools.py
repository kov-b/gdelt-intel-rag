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
