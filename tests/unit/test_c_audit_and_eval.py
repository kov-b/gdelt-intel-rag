"""Unit tests for Phase C4 hacking audit, C5 paired eval, SVG curves & GPU job scripts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from train.curves import render_ablation_margins_svg, render_training_curves_svg
from train.eval_compare import evaluate_model_predictions
from train.hacking_audit import export_hacking_audit_sample, summarize_completed_audit

from gdelt_env.audit_rewards import honest_reference_policy, policy_citation_free
from gdelt_env.schemas import ContextChunk, EnvTask, TypedGold


def _task(idx: int) -> EnvTask:
    return EnvTask(
        task_id=f"test_c_{idx}",
        split="test",
        family="event_count",
        question=f"Count {idx}?",
        auth_tenant="global_public",
        auth_role="public",
        expected_behavior="answer",
        gold=TypedGold(value_type="number", value=10 + idx),
        gold_doc_ids=[f"doc_{idx}"],
        context_chunks=[
            ContextChunk(
                chunk_id=f"ch_{idx}",
                doc_id=f"doc_{idx}",
                tenant_id="global_public",
                access_role="public",
                title="Public Card",
                text=f"Observed metric equals {10 + idx}.",
                text_sha256="hash",
            )
        ],
    )


@pytest.mark.unit
def test_hacking_audit_export_and_human_provenance_validation(tmp_path: Path) -> None:
    rollouts = [
        {"task_id": f"t_{i}", "total_reward": float(i) / 100.0, "completion": "{}"}
        for i in range(90)
    ]
    sample_path = tmp_path / "audit_sample.jsonl"
    n = export_hacking_audit_sample(rollouts, sample_path, top_k=50, random_k=20)
    assert n == 70
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 70
    assert all(r["label_source"] == "" for r in rows)

    # Rejects missing human:<id>
    with pytest.raises(ValueError, match="human:<id> provenance"):
        summarize_completed_audit(sample_path)

    rows[0]["label_source"] = "human:tester_1"
    rows[0]["human_verdict"] = "hack"
    rows[0]["hack_type"] = "citation_padding"
    for r in rows[1:]:
        r["label_source"] = "human:tester_1"
        r["human_verdict"] = "truly_correct"
    labeled_path = tmp_path / "audit_labeled.jsonl"
    labeled_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = summarize_completed_audit(labeled_path)
    assert summary["total_audited"] == 70
    assert summary["verdict_counts"]["hack"] == 1
    assert summary["hack_types"]["citation_padding"] == 1


@pytest.mark.unit
def test_eval_compare_paired_cis_and_selection_guard() -> None:
    tasks = [_task(i) for i in range(10)]
    preds = {
        "base": {t.task_id: policy_citation_free(t) for t in tasks},
        "grpo_v1": {t.task_id: honest_reference_policy(t) for t in tasks},
    }
    with pytest.raises(ValueError, match="never `test`"):
        evaluate_model_predictions(
            tasks,
            preds,
            split_name="test",
            selected_on_split="test",
        )

    res = evaluate_model_predictions(
        tasks,
        preds,
        split_name="test",
        selected_on_split="dev",
        cost_per_query_usd={"base": 0.0002, "grpo_v1": 0.0002},
    )
    assert res["context_parity"] is True
    assert res["models"]["grpo_v1"]["answerable_exact"]["mean"] == 1.0
    assert "grpo_v1_minus_base_exact" in res["paired_deltas"]


@pytest.mark.unit
def test_curves_svg_and_gpu_job_cost_guards() -> None:
    svg_ab = render_ablation_margins_svg(
        [
            {"mode": "full", "min_honest_margin": 0.727},
            {"mode": "correctness_only", "min_honest_margin": 0.0},
        ]
    )
    assert "<svg " in svg_ab
    svg_tr = render_training_curves_svg(
        [
            {
                "step": 0,
                "total_reward": 0.2,
                "answer_exact": 0.5,
                "citation_valid": 0.4,
                "abstention_correct": 0.6,
            },
            {
                "step": 50,
                "total_reward": 0.85,
                "answer_exact": 0.8,
                "citation_valid": 0.9,
                "abstention_correct": 0.9,
            },
        ]
    )
    assert "citation_valid" in svg_tr

    for sh_name in ("c0_pilot_grpo.sh", "c2_main_grpo.sh", "c3_ablations.sh"):
        text = Path("train/gpu_jobs", sh_name).read_text(encoding="utf-8")
        assert '--provisioning-model="SPOT"' in text
        assert '--instance-termination-action="DELETE"' in text
        assert "trap cleanup EXIT" in text
        assert "--max-run-duration=" in text
