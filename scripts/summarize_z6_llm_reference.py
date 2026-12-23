#!/usr/bin/env python3
"""Summarize Z6 faithfulness judge agreement against Claude and 3-model majority (not human).

Reads:
- `evals/labels/faithfulness_v2_dev_150.jsonl` (150 rows, `label_source: "claude"`)
- `evals/labels/faithfulness_v2_disagreements_gpt6.jsonl`
  (14 disagreements, `label_source: "gpt-6"`)
- `evals/results/judge_calibration/`
  `v0.2c_tuned_rag_no_abstain_dev__2026-12-22T10-57-06Z.per_query.jsonl`

Writes `evals/results/faithfulness_v2_llm_majority_ref.json` with `human_evidence: false`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.stats import wilson_ci  # noqa: E402

DEFAULT_CLAUDE_LABELS = Path("evals/labels/faithfulness_v2_dev_150.jsonl")
DEFAULT_TIEBREAKER_LABELS = Path("evals/labels/faithfulness_v2_disagreements_gpt6.jsonl")
DEFAULT_PER_QUERY_DEV = Path(
    "evals/results/judge_calibration/"
    "v0.2c_tuned_rag_no_abstain_dev__2026-12-22T10-57-06Z.per_query.jsonl"
)
DEFAULT_CLAUDE_REF_REPORT = Path("evals/results/faithfulness_v2_claude_ref.json")
DEFAULT_OUTPUT = Path("evals/results/faithfulness_v2_llm_majority_ref.json")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _rate_with_ci(hits: int, total: int) -> tuple[float, list[float]]:
    if total <= 0:
        return 0.0, [0.0, 0.0]
    lo, hi = wilson_ci(hits, total)
    return round(hits / total, 4), [lo, hi]


def _split_agreement(records: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    n = len(records)
    agree = sum(1 for ref, pred in records if ref == pred)
    rate, ci = _rate_with_ci(agree, n)
    return {
        "n": n,
        "agree": agree,
        "disagree": n - agree,
        "agreement_rate": rate,
        "agreement_ci95": ci,
    }


def _summarize_unfaithful_detection(
    rows: Sequence[tuple[str, str, str, bool, bool]],
) -> dict[str, Any]:
    """Summarize caught/missed unfaithful answers and false alarms vs an LLM reference."""
    caught_ids: list[str] = []
    missed_rows: list[dict[str, str]] = []
    false_alarm_rows: list[dict[str, str]] = []

    for label_id, qid, split_half, ref_faithful, judge_pred in rows:
        entry = {"label_id": label_id, "qid": qid, "split_half": split_half}
        if not ref_faithful:
            if not judge_pred:
                caught_ids.append(label_id)
            else:
                missed_rows.append(entry)
        elif not judge_pred:
            false_alarm_rows.append(entry)

    ref_unfaithful = len(caught_ids) + len(missed_rows)
    caught_rate, caught_ci = _rate_with_ci(len(caught_ids), ref_unfaithful)
    return {
        "unfaithful_count": ref_unfaithful,
        "judge_caught_unfaithful_count": len(caught_ids),
        "judge_caught_unfaithful_rate": caught_rate,
        "judge_caught_unfaithful_ci95": caught_ci,
        "judge_caught_unfaithful_label_ids": caught_ids,
        "judge_missed_unfaithful_count": len(missed_rows),
        "judge_missed_unfaithful_rows": missed_rows,
        "judge_false_alarm_count": len(false_alarm_rows),
        "judge_false_alarm_rows": false_alarm_rows,
    }


def compute_llm_reference_summary(
    *,
    claude_labels: Path,
    tiebreaker_labels: Path,
    per_query_dev: Path,
    claude_ref_report: Path | None = None,
) -> dict[str, Any]:
    """Compute LLM reference agreement metrics for Claude (150) and 3-model majority."""
    claude_rows = sorted(_load_jsonl(claude_labels), key=lambda r: str(r["label_id"]))
    tiebreaker_rows = sorted(_load_jsonl(tiebreaker_labels), key=lambda r: str(r["label_id"]))
    pq_rows = _load_jsonl(per_query_dev)
    pq_by_qid = {str(r["qid"]): r for r in pq_rows}

    if not claude_rows:
        raise ValueError(f"Empty Claude labels file: {claude_labels}")

    claude_by_lid: dict[str, dict[str, Any]] = {}
    disagreement_lids: set[str] = set()
    for row in claude_rows:
        lid = str(row["label_id"])
        src = str(row.get("label_source", "")).strip()
        if src != "claude":
            raise ValueError(f"{lid}: expected label_source 'claude', got {src!r}")
        if not isinstance(row.get("gold_faithful"), bool):
            raise ValueError(f"{lid}: gold_faithful must be a boolean")
        qid = str(row["qid"])
        if qid not in pq_by_qid:
            raise ValueError(f"{lid}: qid {qid!r} missing from {per_query_dev}")
        faith = pq_by_qid[qid].get("faithfulness")
        if not isinstance(faith, dict) or not isinstance(faith.get("passed"), bool):
            raise ValueError(f"{lid}: qid {qid!r} missing boolean faithfulness.passed")
        claude_by_lid[lid] = row
        if faith["passed"] != row["gold_faithful"]:
            disagreement_lids.add(lid)

    tiebreaker_by_lid: dict[str, dict[str, Any]] = {}
    tiebreaker_sources: set[str] = set()
    for row in tiebreaker_rows:
        lid = str(row["label_id"])
        src = str(row.get("label_source", "")).strip()
        if not src or src.startswith("human:"):
            raise ValueError(
                f"{lid}: tiebreaker label_source must be a non-human model name, got {src!r}"
            )
        if row.get("human_evidence") is not False:
            raise ValueError(f"{lid}: tiebreaker row must have human_evidence: false")
        if not isinstance(row.get("gold_faithful"), bool):
            raise ValueError(f"{lid}: tiebreaker gold_faithful must be a boolean")
        tiebreaker_sources.add(src)
        tiebreaker_by_lid[lid] = row

    if set(tiebreaker_by_lid.keys()) != disagreement_lids:
        missing = sorted(disagreement_lids - set(tiebreaker_by_lid.keys()))
        extra = sorted(set(tiebreaker_by_lid.keys()) - disagreement_lids)
        raise ValueError(
            "Tiebreaker label_ids do not match exact Gemini-vs-Claude disagreement set "
            f"(missing={missing}, extra={extra})"
        )

    vs_claude_tuples: list[tuple[str, str, str, bool, bool]] = []
    vs_claude_tune: list[tuple[bool, bool]] = []
    vs_claude_held: list[tuple[bool, bool]] = []

    disagree_maj_tuples: list[tuple[str, str, str, bool, bool]] = []
    full_maj_tuples: list[tuple[str, str, str, bool, bool]] = []

    tiebreaker_sides_with_judge = 0
    tiebreaker_sides_with_claude = 0

    for row in claude_rows:
        lid = str(row["label_id"])
        qid = str(row["qid"])
        split_half = str(row["split_half"])
        claude_val = bool(row["gold_faithful"])
        judge_val = bool(pq_by_qid[qid]["faithfulness"]["passed"])

        vs_claude_tuples.append((lid, qid, split_half, claude_val, judge_val))
        if split_half == "tune":
            vs_claude_tune.append((claude_val, judge_val))
        elif split_half == "held_out":
            vs_claude_held.append((claude_val, judge_val))

        if judge_val == claude_val:
            # 2-of-2 unanimous agreement fixes the 3-model majority regardless of tiebreaker.
            maj_val = judge_val
        else:
            tb_val = bool(tiebreaker_by_lid[lid]["gold_faithful"])
            maj_val = (int(judge_val) + int(claude_val) + int(tb_val)) >= 2
            if tb_val == judge_val:
                tiebreaker_sides_with_judge += 1
            else:
                tiebreaker_sides_with_claude += 1
            disagree_maj_tuples.append((lid, qid, split_half, maj_val, judge_val))

        full_maj_tuples.append((lid, qid, split_half, maj_val, judge_val))

    vs_claude_overall = _split_agreement([(ref, pred) for _, _, _, ref, pred in vs_claude_tuples])
    vs_claude_tune_stats = _split_agreement(vs_claude_tune)
    vs_claude_held_stats = _split_agreement(vs_claude_held)

    if claude_ref_report is not None and claude_ref_report.is_file():
        expected = json.loads(claude_ref_report.read_text(encoding="utf-8"))
        for key, actual in (
            ("overall", vs_claude_overall),
            ("tune", vs_claude_tune_stats),
            ("held_out", vs_claude_held_stats),
        ):
            exp = expected.get(key, {})
            if exp.get("n") != actual["n"] or exp.get("agree") != actual["agree"]:
                raise ValueError(
                    f"Computed judge_vs_claude {key} ({actual['agree']}/{actual['n']}) "
                    f"does not match {claude_ref_report} ({exp.get('agree')}/{exp.get('n')})"
                )

    disagree_overall = _split_agreement([(ref, pred) for _, _, _, ref, pred in disagree_maj_tuples])
    disagree_det = _summarize_unfaithful_detection(disagree_maj_tuples)
    full_overall = _split_agreement([(ref, pred) for _, _, _, ref, pred in full_maj_tuples])
    full_det = _summarize_unfaithful_detection(full_maj_tuples)
    claude_det = _summarize_unfaithful_detection(vs_claude_tuples)

    judge_models = sorted(
        {str(r.get("judge_model") or "") for r in pq_rows if r.get("judge_model")}
    )
    tiebreaker_name = ",".join(sorted(tiebreaker_sources))

    return {
        "schema_version": "2.0",
        "kind": "judge_llm_reference_and_majority_summary",
        "human_evidence": False,
        "label_sources": {
            "primary_reference": "claude",
            "disagreement_tiebreaker": tiebreaker_name,
            "judge_model": judge_models[0] if len(judge_models) == 1 else "gemini-3.1-flash-lite",
        },
        "inputs": {
            "claude_labels": str(claude_labels),
            "tiebreaker_labels": str(tiebreaker_labels),
            "per_query_dev": str(per_query_dev),
        },
        "note": (
            "LLM reference agreement only; not human evidence and not human-gold TPR/TNR. "
            f"Unfaithful counts are small ({claude_det['unfaithful_count']} vs Claude; "
            f"{disagree_det['unfaithful_count']} on the {len(disagree_maj_tuples)} disagreements; "
            f"{full_det['unfaithful_count']} across {len(full_maj_tuples)} implied majority), "
            "so negative-class Wilson CIs are wide."
        ),
        "judge_vs_claude_150": {
            **vs_claude_overall,
            "tune": vs_claude_tune_stats,
            "held_out": vs_claude_held_stats,
            "claude_unfaithful_count": claude_det["unfaithful_count"],
            **{k: v for k, v in claude_det.items() if k != "unfaithful_count"},
        },
        "disagreements_14_vs_three_model_majority": {
            **disagree_overall,
            "tiebreaker_sides_with_judge": tiebreaker_sides_with_judge,
            "tiebreaker_sides_with_claude": tiebreaker_sides_with_claude,
            "majority_unfaithful_count": disagree_det["unfaithful_count"],
            **{k: v for k, v in disagree_det.items() if k != "unfaithful_count"},
        },
        "full_150_implied_three_model_majority": {
            **full_overall,
            "independence_caveat": (
                "The Gemini judge is one of the three voters, and the tiebreaker model "
                "only reviewed the 14 rows where the judge and Claude disagreed."
            ),
            "majority_unfaithful_count": full_det["unfaithful_count"],
            **{k: v for k, v in full_det.items() if k != "unfaithful_count"},
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute Z6 judge agreement vs Claude (150) and 3-model majority."
    )
    parser.add_argument("--claude-labels", type=Path, default=DEFAULT_CLAUDE_LABELS)
    parser.add_argument("--tiebreaker-labels", type=Path, default=DEFAULT_TIEBREAKER_LABELS)
    parser.add_argument("--per-query-dev", type=Path, default=DEFAULT_PER_QUERY_DEV)
    parser.add_argument("--claude-ref-report", type=Path, default=DEFAULT_CLAUDE_REF_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    summary = compute_llm_reference_summary(
        claude_labels=args.claude_labels,
        tiebreaker_labels=args.tiebreaker_labels,
        per_query_dev=args.per_query_dev,
        claude_ref_report=args.claude_ref_report,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
