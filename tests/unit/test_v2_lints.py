"""Unit tests for Phase Z0.3 lint scripts: provenance_lint, date_literal_lint, counterweights."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import claims  # noqa: E402
import date_literal_lint  # noqa: E402
import provenance_lint  # noqa: E402


@pytest.mark.unit
def test_provenance_lint_accepts_valid_human_label_and_l3_gate(tmp_path: Path) -> None:
    human_file = tmp_path / "evals" / "human" / "batch1.jsonl"
    human_file.parent.mkdir(parents=True)
    human_file.write_text(
        json.dumps({"id": "q1", "label_source": "human:k_reviewer_1"}) + "\n",
        encoding="utf-8",
    )

    gate_file = tmp_path / "docs" / "human_gates" / "Z6-self-use.md"
    gate_file.parent.mkdir(parents=True)
    gate_file.write_text("# HUMAN gate Z6-self-use\n- **Status:** done (2026-12-20)\n")

    res_file = tmp_path / "evals" / "results" / "v2.0_l3.json"
    res_file.parent.mkdir(parents=True)
    res_file.write_text(
        json.dumps(
            {
                "trace_level": "L3",
                "human_gate_record": "docs/human_gates/Z6-self-use.md",
            }
        ),
        encoding="utf-8",
    )

    assert provenance_lint.lint_provenance(tmp_path) == []


@pytest.mark.unit
def test_provenance_lint_flags_missing_human_label_source_and_unverified_l3(
    tmp_path: Path,
) -> None:
    # 1. File in evals/human/ missing human:<id>
    bad_human = tmp_path / "evals" / "human" / "labels.jsonl"
    bad_human.parent.mkdir(parents=True)
    bad_human.write_text(
        json.dumps({"id": "q1", "label_source": "autonomous_v1"}) + "\n",
        encoding="utf-8",
    )

    # 2. Review Markdown claiming human audit without label_source
    bad_review = tmp_path / "docs" / "reviews" / "outside.md"
    bad_review.parent.mkdir(parents=True)
    bad_review.write_text("# Review\nCompleted human review of all outputs.\n", encoding="utf-8")

    # 3. Results JSON claiming L3 with missing / waiting gate
    bad_res = tmp_path / "evals" / "results" / "fake_l3.json"
    bad_res.parent.mkdir(parents=True)
    bad_res.write_text(json.dumps({"trace_level": "L3"}), encoding="utf-8")

    # 4. Results JSON claiming L4 linked to a gate still waiting
    gate_wait = tmp_path / "docs" / "human_gates" / "Z6-outside.md"
    gate_wait.parent.mkdir(parents=True)
    gate_wait.write_text("# HUMAN gate\n- **Status:** waiting\n", encoding="utf-8")
    bad_l4 = tmp_path / "evals" / "results" / "fake_l4.json"
    bad_l4.write_text(
        json.dumps(
            {
                "trace_level": "L4",
                "human_gate_record": "docs/human_gates/Z6-outside.md",
            }
        ),
        encoding="utf-8",
    )

    violations = provenance_lint.lint_provenance(tmp_path)
    joined = "\n".join(violations)
    assert "evals/human/labels.jsonl" in joined
    assert "docs/reviews/outside.md" in joined
    assert "evals/results/fake_l3.json" in joined
    assert "evals/results/fake_l4.json" in joined
    assert len(violations) == 4


@pytest.mark.unit
def test_date_literal_lint_catches_iso_and_constructor_dates_in_src(tmp_path: Path) -> None:
    src_pkg = tmp_path / "src" / "pkg"
    src_pkg.mkdir(parents=True)
    (src_pkg / "clean.py").write_text(
        '"""Clean module discussing 2026-12-09 only in docstring."""\n'
        "import datetime as dt\n"
        "def today() -> dt.date:\n"
        "    return dt.datetime.now(dt.UTC).date()\n",
        encoding="utf-8",
    )
    (src_pkg / "bad.py").write_text(
        'import datetime as dt\nANCHOR_STR = "2026-12-09"\nANCHOR_OBJ = dt.date(2026, 12, 9)\n',
        encoding="utf-8",
    )

    violations = date_literal_lint.lint_date_literals(tmp_path)
    assert len(violations) == 2
    assert any("bad.py:2" in v and "2026-12-09" in v for v in violations)
    assert any("bad.py:3" in v and "date(2026" in v for v in violations)


@pytest.mark.unit
def test_claims_counterweights_lint_passes_and_fails_per_m1_rule(tmp_path: Path) -> None:
    cw_cfg = REPO_ROOT / "config" / "counterweights.yaml"

    good_md = tmp_path / "good.md"
    good_md.write_text(
        "Observed faithfulness is 96.2% with 39.2% false abstention and 60.8% coverage.\n\n"
        "Abstention accuracy is 100.0% alongside 39.2% false abstention.\n\n"
        "Timeline kendall tau is 1.0 with event recall 0.359.\n\n"
        "Cache-hit latency is 120 ms vs miss-path latency 3400 ms.\n\n"
        "Our system beats naive dense on n = 300 queries (95% CI [+4.1, +11.2] pp).\n",
        encoding="utf-8",
    )
    assert claims.lint_counterweights(good_md, cw_cfg) == []

    bad_md = tmp_path / "bad.md"
    bad_md.write_text(
        "Faithfulness reached 96.2%.\n\n"
        "Abstention accuracy was 100.0%.\n\n"
        "Timeline kendall tau reached 1.0 and date accuracy 1.0.\n\n"
        "Cache-hit latency was 120 ms.\n\n"
        "Our system beats naive dense by 12%.\n",
        encoding="utf-8",
    )
    errors = claims.lint_counterweights(bad_md, cw_cfg)
    joined = "\n".join(errors)
    assert "faithfulness_counterweight" in joined
    assert "abstention_counterweight" in joined
    assert "timeline_order_counterweight" in joined
    assert "cache_hit_latency_counterweight" in joined
    assert "beats_comparison_counterweight" in joined

    exit_code = claims.main(
        ["lint", "--counterweights", "--counterweights-config", str(cw_cfg), str(bad_md)]
    )
    assert exit_code == 1


@pytest.mark.unit
def test_provenance_lint_rejects_citing_non_human_evidence_report_as_human(
    tmp_path: Path,
) -> None:
    res_dir = tmp_path / "evals" / "results"
    res_dir.mkdir(parents=True)
    (res_dir / "faithfulness_v2_claude_ref.json").write_text(
        json.dumps({"human_evidence": False, "overall": {"agreement_rate": 0.9}}),
        encoding="utf-8",
    )
    (res_dir / "faithfulness_v2_human.json").write_text(
        json.dumps({"human_evidence": True, "overall": {"tpr": 0.9}}),
        encoding="utf-8",
    )
    rep_dir = tmp_path / "reports" / "judge_validation"
    rep_dir.mkdir(parents=True)
    (rep_dir / "claude_alt.json").write_text(
        json.dumps({"metadata": {"human_evidence": False}}),
        encoding="utf-8",
    )

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True)

    # Clean docs: negated DEV-009 wording, separate bullets, neutral wording, human_evidence=true.
    (docs_dir / "deviations.md").write_text(
        "| DEV-009 | Z6 | §Z6.2 | These labels are not human evidence. "
        "Results in `evals/results/faithfulness_v2_claude_ref.json` are agreement with Claude "
        "rather than TPR/TNR against human gold. | Verified not human-labelled. |\n",
        encoding="utf-8",
    )
    (docs_dir / "gate.md").write_text(
        "- **Human instructions:** Fill `label_source: human:owner` on human-labelled rows.\n"
        "- **Reference note:** `evals/results/faithfulness_v2_claude_ref.json` "
        "is not human evidence.\n",
        encoding="utf-8",
    )
    (docs_dir / "good_human.md").write_text(
        "The human-labelled report `evals/results/faithfulness_v2_human.json` passed.\n",
        encoding="utf-8",
    )
    assert provenance_lint.lint_provenance(tmp_path) == []

    # Bad docs across README.md, docs/*.md, reports/*.md:
    # 1) Full path + [src:...] tag in README.md
    (tmp_path / "README.md").write_text(
        "Human-labelled judge accuracy reached "
        "90%[src:evals/results/faithfulness_v2_claude_ref.json#overall.agreement_rate].\n",
        encoding="utf-8",
    )
    # 2) Basename + unrelated inline label_source + earlier sentence with 'No'
    (docs_dir / "bad_review.md").write_text(
        "label_source: human:kov\n\n"
        "No retries were needed. "
        "The report `faithfulness_v2_claude_ref.json` is human gold.\n",
        encoding="utf-8",
    )
    # 3) Report under reports/ cited as labelled by a human
    (tmp_path / "reports" / "summary.md").write_text(
        "See `reports/judge_validation/claude_alt.json`, labelled by a human reviewer.\n",
        encoding="utf-8",
    )
    # 4) Human-verified wording
    (docs_dir / "bad_verified.md").write_text(
        "Metrics in `faithfulness_v2_claude_ref.json` are human-verified.\n",
        encoding="utf-8",
    )

    violations = provenance_lint.lint_provenance(tmp_path)
    joined = "\n".join(violations)
    assert "README.md:1" in joined
    assert "docs/bad_review.md:3" in joined
    assert "reports/summary.md:1" in joined
    assert "docs/bad_verified.md:1" in joined
    assert len(violations) == 4
