"""Unit tests for Phase Z6 blind judge labelling, Cohen's kappa, Rogan-Gladen & trace coding."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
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
            "judge_pred": i % 3 != 0,
        }
        for i in range(20)
    ]
    batch_path = tmp_path / "batch.jsonl"
    exp = export_blind_label_batch(recs, batch_path, sample_size=16, second_annotator_size=6)
    assert exp["exported"] == 16
    assert exp["kappa_subset_count"] == 6

    rows = [json.loads(line) for line in batch_path.read_text(encoding="utf-8").splitlines()]
    assert all(r["label_source"] == "" and r["gold_faithful"] is None for r in rows)

    with pytest.raises(ValueError, match="expected 'human:<id>'"):
        summarize_v2_judge_validation(batch_path)

    for idx, row in enumerate(rows):
        row["label_source"] = "human:owner_1"
        row["gold_faithful"] = bool(row["judge_pred"]) if idx < 14 else not bool(row["judge_pred"])
        if row["in_kappa_subset"]:
            row["second_label_source"] = "human:peer_2"
            row["second_gold_faithful"] = row["gold_faithful"]

    labeled_path = tmp_path / "labeled.jsonl"
    labeled_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = summarize_v2_judge_validation(labeled_path)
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
