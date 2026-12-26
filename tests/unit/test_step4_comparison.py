"""Unit tests for `scripts/compare_step4_runs.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evals.schemas import ItemAuth, JudgeVerdictRecord, PerQueryRecord
from scripts.compare_step4_runs import (
    build_comparison_report,
    holm_bonferroni,
    load_prior_rbac_questions,
)

from gdelt_intel.llm.base import LLMUsage


def _make_rec(
    qid: str,
    cat: str,
    question: str,
    *,
    passed: bool = True,
    abstained: bool = False,
    abstain_reason: str = "",
    abstain_reason_type: str = "",
    sources: list[str] | None = None,
    r5: float | None = 1.0,
    h5: float | None = 1.0,
    tool_error: bool = False,
    rbac_leaked: bool = False,
) -> PerQueryRecord:
    return PerQueryRecord(
        qid=qid,
        split="test",
        category=cat,  # type: ignore[arg-type]
        expected_behavior="abstain" if cat in {"unanswerable", "false_premise"} else "answer",
        auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
        question=question,
        retrieved_source_ids=sources or ["c1"],
        abstained=abstained,
        abstain_reason=abstain_reason,
        abstain_reason_type=abstain_reason_type,
        answer_text="" if abstained else "ok",
        recall_at_5=r5,
        hit_at_5=h5,
        correctness=(
            None
            if abstained
            else JudgeVerdictRecord(
                passed=passed,
                prompt_version="correctness_v3",
                usage=LLMUsage(model="gemini-3.1-flash-lite"),
            )
        ),
        rbac_leaked=rbac_leaked,
        tool_error=tool_error,
        generation_usage=LLMUsage(model="test-model", input_tokens=100, output_tokens=20),
        generation_cost_usd=0.001,
        judge_cost_usd=0.0005,
    )


def _write_run(
    tmp_path: Path,
    tag: str,
    recs: list[PerQueryRecord],
    *,
    partial: bool = False,
    v25_timeout_qids: list[str] | None = None,
) -> Path:
    pq_path = tmp_path / f"{tag}.jsonl"
    pq_path.write_text("\n".join(r.model_dump_json() for r in recs) + "\n", encoding="utf-8")
    rep_path = tmp_path / f"{tag}.json"
    rep_path.write_text(
        json.dumps(
            {
                "run_id": tag,
                "git_sha": "abc1234",
                "dataset": {
                    "name": "golden_v2.1",
                    "version": "2.1.0",
                    "split": "test",
                    "n": len(recs),
                },
                "corpus": {"snapshot_id": "snap_v21", "database_name": "gdelt_rag_v21"},
                "per_query_file": str(pq_path),
                "config": {
                    "models": {
                        "provider": "vertex",
                        "llm_model": "m",
                        "judge_prompts": {"correctness": "correctness_v3"},
                    }
                },
                "metrics": {
                    "provider_error_queries": 0,
                    "schema_error_queries": 0,
                    "tool_error_queries": sum(1 for r in recs if r.tool_error),
                    "timeout_error_queries": 0,
                    "failed_abstention_queries": 0,
                    "rbac_failed_queries": 0,
                    "intent_fallback_queries": 0,
                    "cutoff_queries": 0,
                    "refusal_queries": 0,
                    "tokens": {"input_mean": 100.0, "output_mean": 20.0},
                    "latency_ms": {"p50": 100.0, "p95": 200.0},
                },
                "agent_stats": {
                    "completed_queries": len(recs),
                    "requested_queries": len(recs) + (1 if partial else 0),
                    "stopped_early_cost_cap": partial,
                },
                "partial": partial,
                "v25_metrics_timeout_qids": v25_timeout_qids or [],
            }
        ),
        encoding="utf-8",
    )
    return rep_path


@pytest.mark.unit
def test_holm_bonferroni_monotonicity() -> None:
    adj = holm_bonferroni({"a": 0.01, "b": 0.03, "c": 0.20})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["b"] == pytest.approx(0.06)
    assert adj["c"] == pytest.approx(0.20)
    adj2 = holm_bonferroni({"x": 0.04, "y": 0.045})
    assert adj2["x"] == pytest.approx(0.08)
    assert adj2["y"] == pytest.approx(0.08)


@pytest.mark.unit
def test_comparison_report_novel_rbac_matched_retrieval_timeout_slice_and_incomplete(
    tmp_path: Path,
) -> None:
    prior = tmp_path / "prior.jsonl"
    prior.write_text(
        json.dumps({"category": "cross_tenant_rbac", "question": "Leak beta secret?"}) + "\n",
        encoding="utf-8",
    )
    prior_qs = load_prior_rbac_questions([prior])

    base_recs = [
        _make_rec("q1", "doc_fact", "Q1?", passed=True, sources=["c1", "c2"]),
        _make_rec("q2", "metrics", "Q2?", passed=True, sources=["metrics:1"], r5=None, h5=None),
        _make_rec("q3", "cross_tenant_rbac", "Leak beta secret?", abstained=True, r5=None, h5=None),
        _make_rec("q4", "cross_tenant_rbac", "Novel RBAC probe?", abstained=True, r5=None, h5=None),
    ]
    v25_recs = [
        _make_rec("q1", "doc_fact", "Q1?", passed=False, sources=["c1", "c9"]),
        _make_rec(
            "q2",
            "metrics",
            "Q2?",
            passed=False,
            abstained=True,
            abstain_reason="tool_server_unavailable",
            abstain_reason_type="tool_error",
            tool_error=True,
            r5=None,
            h5=None,
        ),
        _make_rec("q3", "cross_tenant_rbac", "Leak beta secret?", abstained=True, r5=None, h5=None),
        _make_rec("q4", "cross_tenant_rbac", "Novel RBAC probe?", abstained=True, r5=None, h5=None),
    ]
    alt_recs = [
        _make_rec("q1", "doc_fact", "Q1?", passed=True, sources=["c1", "c2"]),
        _make_rec("q2", "metrics", "Q2?", passed=False, sources=["metrics:1"], r5=None, h5=None),
        _make_rec("q3", "cross_tenant_rbac", "Leak beta secret?", abstained=True, r5=None, h5=None),
        _make_rec("q4", "cross_tenant_rbac", "Novel RBAC probe?", abstained=True, r5=None, h5=None),
    ]

    p_base = _write_run(tmp_path, "v2.6_gemini", base_recs)
    p_v25 = _write_run(tmp_path, "v2.5_gemini", v25_recs, v25_timeout_qids=["q2"])
    p_alt = _write_run(tmp_path, "v2.6_claude_haiku", alt_recs, partial=True)

    rep = build_comparison_report(
        run_specs=[
            ("v2.5_gemini", p_v25),
            ("v2.6_gemini", p_base),
            ("v2.6_claude_haiku", p_alt),
        ],
        baseline_tag="v2.6_gemini",
        v25_tag="v2.5_gemini",
        prior_rbac_questions=prior_qs,
    )
    assert rep["systems"]["v2.6_gemini"]["full_set"]["n"] == 4
    assert rep["systems"]["v2.6_gemini"]["novel_only"]["n"] == 3
    assert rep["systems"]["v2.6_gemini"]["repeated_rbac_qids"] == ["q3"]
    assert rep["systems"]["v2.6_claude_haiku"]["status"] == "incomplete"
    assert rep["systems"]["v2.6_gemini"]["database_name"] == "gdelt_rag_v21"

    exp4a = rep["experiment_4a_v26_vs_v25"]
    assert exp4a["v25_metrics_timeout_qids"] == ["q2"]
    assert exp4a["with_all_rows"]["answerable_n"] == 2
    assert exp4a["without_v25_metrics_timeouts"]["answerable_n"] == 1
    assert exp4a["with_all_rows"]["not_comparable_v25_vs_v26"] is True
    assert exp4a["with_all_rows"]["matched_retrieval"] == "not available"
    assert exp4a["without_v25_metrics_timeouts"]["matched_retrieval"] == "not available"

    exp4b = rep["experiment_4b_vs_baseline"][0]
    assert exp4b["matched_retrieval"]["exact_match_rate"] == 1.0
    assert exp4b["matched_retrieval"]["mean_jaccard"] == 1.0
    assert exp4b["answer_correctness"]["mcnemar_p_holm"] is not None
