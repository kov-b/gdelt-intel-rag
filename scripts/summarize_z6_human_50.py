#!/usr/bin/env python3
"""Summarize Z6 faithfulness judge checks against the 50-row AI-assisted answer key.

Reads:
- `evals/labels/faithfulness_v2_human_50.jsonl` (50 `in_kappa_subset` rows, `ai:kov`
  AI-assisted answer key; not a blind 3-reviewer human consensus and not human evidence)
- `evals/labels/faithfulness_v2_dev_150.jsonl` (Claude reference for 50-row comparison)
- `evals/results/judge_calibration/`
  `v0.2c_tuned_rag_no_abstain_dev__2026-12-22T10-57-06Z.per_query.jsonl`

Writes `reports/judge_validation/faithfulness_v2_human_50.json` with `human_evidence: false`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.stats import wilson_ci  # noqa: E402

_AI_KEY_SOURCE_RE = re.compile(r"^ai:[A-Za-z0-9_.-]+$")

DEFAULT_KEY_LABELS = Path("evals/labels/faithfulness_v2_human_50.jsonl")
DEFAULT_CLAUDE_LABELS = Path("evals/labels/faithfulness_v2_dev_150.jsonl")
DEFAULT_PER_QUERY_DEV = Path(
    "evals/results/judge_calibration/"
    "v0.2c_tuned_rag_no_abstain_dev__2026-12-22T10-57-06Z.per_query.jsonl"
)
DEFAULT_OUTPUT = Path("reports/judge_validation/faithfulness_v2_human_50.json")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _rate_ci(hits: int, total: int) -> tuple[float, list[float]]:
    if total <= 0:
        return 0.0, [0.0, 0.0]
    lo, hi = wilson_ci(hits, total)
    return round(hits / total, 4), [lo, hi]


def _compute_binary_metrics(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    """Compute confusion counts, agreement, TPR, and TNR with 95% Wilson CIs."""
    tp = sum(1 for gold, pred in pairs if gold and pred)
    fn = sum(1 for gold, pred in pairs if gold and not pred)
    tn = sum(1 for gold, pred in pairs if not gold and not pred)
    fp = sum(1 for gold, pred in pairs if not gold and pred)
    n = len(pairs)
    agree = tp + tn
    agree_rate, agree_ci = _rate_ci(agree, n)
    tpr, tpr_ci = _rate_ci(tp, tp + fn)
    tnr, tnr_ci = _rate_ci(tn, tn + fp)
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "gold_true": tp + fn,
        "gold_false": tn + fp,
        "agree": agree,
        "disagree": n - agree,
        "agreement_rate": agree_rate,
        "agreement_ci95": agree_ci,
        "tpr": tpr,
        "tpr_ci95": tpr_ci,
        "tnr": tnr,
        "tnr_ci95": tnr_ci,
    }


def compute_ai_key_50_summary(
    *,
    key_labels: Path,
    per_query_dev: Path,
    claude_labels: Path | None = None,
) -> dict[str, Any]:
    """Validate provenance and compute judge agreement against the 50-row AI-assisted answer key."""
    rows = sorted(_load_jsonl(key_labels), key=lambda r: str(r["label_id"]))
    if len(rows) != 50:
        raise ValueError(f"Expected 50 AI-assisted answer-key rows, found {len(rows)}")

    pq_rows = _load_jsonl(per_query_dev)
    pq_by_qid = {str(r["qid"]): r for r in pq_rows}

    claude_by_lid: dict[str, bool] = {}
    if claude_labels is not None and claude_labels.is_file():
        for crow in _load_jsonl(claude_labels):
            if isinstance(crow.get("gold_faithful"), bool):
                claude_by_lid[str(crow["label_id"])] = bool(crow["gold_faithful"])

    tune_qids: set[str] = set()
    held_qids: set[str] = set()
    all_pairs: list[tuple[bool, bool]] = []
    tune_pairs: list[tuple[bool, bool]] = []
    held_pairs: list[tuple[bool, bool]] = []
    claude_pairs: list[tuple[bool, bool]] = []

    sources: set[str] = set()
    judge_caught_unfaithful: list[str] = []
    judge_missed_unfaithful: list[dict[str, str]] = []
    judge_false_alarms: list[dict[str, str]] = []
    missed_by_both_judge_and_claude: list[dict[str, str]] = []

    for row in rows:
        lid = str(row["label_id"])
        src = str(row.get("label_source", "")).strip()
        if not _AI_KEY_SOURCE_RE.match(src):
            raise ValueError(
                f"{lid}: expected AI-assisted label_source matching ai:<id>, got {src!r}"
            )
        if row.get("human_evidence") is not False:
            raise ValueError(f"{lid}: expected human_evidence=false on AI-assisted answer key")
        sources.add(src)
        if not row.get("in_kappa_subset"):
            raise ValueError(f"{lid}: expected in_kappa_subset=True")
        gold = row.get("gold_faithful")
        if not isinstance(gold, bool):
            raise ValueError(f"{lid}: gold_faithful must be a boolean")
        qid = str(row["qid"])
        if qid not in pq_by_qid:
            raise ValueError(f"{lid}: qid {qid!r} missing from {per_query_dev}")
        faith = pq_by_qid[qid].get("faithfulness")
        if not isinstance(faith, dict) or not isinstance(faith.get("passed"), bool):
            raise ValueError(f"{lid}: qid {qid!r} missing boolean faithfulness.passed")
        judge_val = bool(faith["passed"])
        half = str(row["split_half"])
        if half == "tune":
            tune_qids.add(qid)
            tune_pairs.append((gold, judge_val))
        elif half == "held_out":
            held_qids.add(qid)
            held_pairs.append((gold, judge_val))
        else:
            raise ValueError(f"{lid}: invalid split_half {half!r}")

        all_pairs.append((gold, judge_val))
        reason = str(row.get("reason", "")).strip()

        if not gold:
            if not judge_val:
                judge_caught_unfaithful.append(lid)
            else:
                judge_missed_unfaithful.append(
                    {"label_id": lid, "qid": qid, "split_half": half, "key_reason": reason}
                )
        elif not judge_val:
            judge_false_alarms.append({"label_id": lid, "qid": qid, "split_half": half})

        if lid in claude_by_lid:
            c_val = claude_by_lid[lid]
            claude_pairs.append((gold, c_val))
            if not gold and judge_val and c_val:
                missed_by_both_judge_and_claude.append(
                    {"label_id": lid, "qid": qid, "split_half": half, "key_reason": reason}
                )

    overlap = sorted(tune_qids & held_qids)
    if overlap:
        raise ValueError(f"qid overlap between tune and held_out: {overlap[:5]}")

    judge_models = sorted(
        {str(r.get("judge_model") or "") for r in pq_rows if r.get("judge_model")}
    )

    return {
        "schema_version": "2.0",
        "kind": "judge_check_ai_key_50",
        "human_evidence": False,
        "label_source": sorted(sources)[0] if len(sources) == 1 else ",".join(sorted(sources)),
        "label_sources": sorted(sources),
        "judge_model": judge_models[0] if len(judge_models) == 1 else "gemini-3.1-flash-lite",
        "review_protocol": (
            "50-row stratified in_kappa_subset labelled with an AI-assisted answer key (ai:kov); "
            "not a blind 3-reviewer human consensus and not human evidence. No human labels or "
            "inter-annotator Cohen's kappa exist yet."
        ),
        "kappa": None,
        "inputs": {
            "reference_labels": str(key_labels),
            "per_query_dev": str(per_query_dev),
            "claude_labels": str(claude_labels) if claude_labels is not None else "",
        },
        "overall": _compute_binary_metrics(all_pairs),
        "tune": _compute_binary_metrics(tune_pairs),
        "held_out": _compute_binary_metrics(held_pairs),
        "ai_key_vs_claude_50": _compute_binary_metrics(claude_pairs) if claude_pairs else None,
        "error_breakdown": {
            "judge_caught_unfaithful_ids": judge_caught_unfaithful,
            "judge_missed_unfaithful_rows": judge_missed_unfaithful,
            "judge_false_alarm_rows": judge_false_alarms,
            "missed_by_both_judge_and_claude_count": len(missed_by_both_judge_and_claude),
            "missed_by_both_judge_and_claude_rows": missed_by_both_judge_and_claude,
        },
        "caveat": (
            "Non-human AI-assisted answer key (label_source='ai:kov', human_evidence=false) on "
            "the 50-row stratified calibration subset (n=6 unfaithful rows, wide TNR CI); "
            "calibration disabled abstention (DEV-008); independent human labels, inter-rater "
            "kappa, and 100 open-coded error-analysis traces remain open."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute Z6 judge agreement against the 50-row AI-assisted answer key."
    )
    parser.add_argument("--labels", type=Path, default=DEFAULT_KEY_LABELS)
    parser.add_argument("--claude-labels", type=Path, default=DEFAULT_CLAUDE_LABELS)
    parser.add_argument("--per-query-dev", type=Path, default=DEFAULT_PER_QUERY_DEV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    summary = compute_ai_key_50_summary(
        key_labels=args.labels,
        per_query_dev=args.per_query_dev,
        claude_labels=args.claude_labels,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
