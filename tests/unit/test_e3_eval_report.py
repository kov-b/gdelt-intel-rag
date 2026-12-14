"""Unit tests for Phase E3 customer Eval-on-Your-Data bootstrap and HTML/JSON reporting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from onboarding.connector import discover_folder_documents
from onboarding.eval_report import (
    bootstrap_tenant_questions,
    build_eval_on_your_data_report,
    export_human_review_sample,
    render_eval_html_report,
)
from onboarding.kit import generate_demo_onboarding_fixture
from onboarding.parsers import parse_file


@pytest.mark.unit
def test_bootstrap_uniqueness_human_draft_export_and_report(tmp_path: Path) -> None:
    fixture_dir = generate_demo_onboarding_fixture(tmp_path / "demo_fintech", count=24)
    discovered = discover_folder_documents(fixture_dir)
    docs = [parse_file(path, access_role=role, root_dir=fixture_dir) for path, role in discovered]

    questions = bootstrap_tenant_questions(docs, tenant_id="demo_fintech", target_count=40)
    assert len(questions) >= 30
    assert len({q.question for q in questions}) == len(questions)
    assert all(q.label_source == "" for q in questions)
    assert any(not q.answerable for q in questions)

    sample_path = tmp_path / "sample.jsonl"
    written = export_human_review_sample(questions, sample_path, sample_size=30)
    assert written == 30
    rows = [
        json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(rows) == 30
    assert all(row["label_source"] == "" for row in rows)

    report = build_eval_on_your_data_report(
        questions,
        tenant_id="demo_fintech",
        display_name="Demo <Fintech> Corp",
        expected_monthly_queries=50_000,
    )
    assert report["offline_simulation"] is True
    assert report["recommended_config"] in {"verifier_cascade", "always_hosted"}
    assert len(report["risk_coverage_curve"]) == 5

    html_doc = render_eval_html_report(report)
    assert "Demo &lt;Fintech&gt; Corp" in html_doc
    assert "<svg " in html_doc
    assert "Risk-Coverage Curve" in html_doc
