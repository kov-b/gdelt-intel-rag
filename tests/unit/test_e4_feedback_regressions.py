"""Deterministic regression tests for exported Phase E4 feedback regression cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from onboarding.feedback_triage import rows_to_regression_cases, write_regression_jsonl


@pytest.mark.unit
def test_rows_to_regression_cases_and_exported_dataset_schema(tmp_path: Path) -> None:
    sample_rows = [
        {
            "feedback_id": "11111111-2222-3333-4444-555555555555",
            "tenant_id": "demo_fintech",
            "role": "analyst",
            "question": "Which control covers POL-FT-004?",
            "reason_category": "wrong_abstention",
            "triaged_by": "automated_demo_triage",
        },
        {
            "feedback_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "tenant_id": "demo_fintech",
            "role": "public",
            "question": "What is the SLA in POL-FT-007?",
            "reason_category": "missing_citation",
            "triaged_by": "automated_demo_triage",
        },
    ]
    cases = rows_to_regression_cases(sample_rows)
    assert len(cases) == 2
    assert cases[0]["expected_behavior"] == "must_answer_when_evidence_present"
    assert cases[1]["expected_behavior"] == "must_attach_valid_chunk_citations"

    out_path = tmp_path / "reg.jsonl"
    assert write_regression_jsonl(cases, out_path) == 2

    repo_reg = Path("evals/datasets/feedback_regressions.jsonl")
    if repo_reg.is_file():
        loaded = [
            json.loads(line) for line in repo_reg.read_text(encoding="utf-8").splitlines() if line
        ]
        assert len(loaded) >= 1
        for item in loaded:
            assert {"case_id", "tenant_id", "role", "question", "expected_behavior"} <= set(
                item.keys()
            )
            assert "human" not in str(item.get("triaged_by", "")).lower()
