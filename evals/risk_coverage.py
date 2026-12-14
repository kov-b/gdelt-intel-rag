#!/usr/bin/env python3
"""Risk-coverage sweep, AURC computation, and DEV operating-point selector (Z3.4)."""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

from evals.schemas import ABSTAIN_CATEGORIES, ANSWERABLE_CATEGORIES, PerQueryRecord
from gdelt_intel.config_hash import get_git_sha

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True, slots=True)
class RiskCoveragePoint:
    """Single threshold operating point along the risk-coverage curve."""

    threshold: float
    coverage: float
    false_abstention_rate: float
    selective_accuracy: float
    selective_risk: float
    answer_correctness: float
    abstention_accuracy: float
    answered_n: int
    answerable_n: int


def extract_confidence_signal(
    record: PerQueryRecord, *, signal_key: str = "top_rerank_prob"
) -> float:
    """Extract numeric confidence feature (`top_rerank_prob`, `top_rerank_logit`, `composite`)."""
    feats = record.confidence_features or {}
    if signal_key == "composite":
        prob = float(feats.get("top_rerank_prob", 0.0))
        cite_ratio = float(feats.get("citation_support_ratio", 1.0))
        return prob * cite_ratio
    if signal_key in feats:
        return float(feats[signal_key])
    # Fallback for historical traces lacking `confidence_features`
    if record.retrieved_scores:
        return float(record.retrieved_scores[0])
    return 0.0


def evaluate_threshold(
    records: list[PerQueryRecord],
    *,
    threshold: float,
    signal_key: str = "top_rerank_prob",
) -> RiskCoveragePoint:
    """Evaluate answer coverage, selective accuracy/risk, and abstention accuracy at `threshold`."""
    ans_recs = [r for r in records if r.category in ANSWERABLE_CATEGORIES]
    abs_recs = [r for r in records if r.category in ABSTAIN_CATEGORIES]

    kept_ans: list[PerQueryRecord] = []
    for r in ans_recs:
        sig = extract_confidence_signal(r, signal_key=signal_key)
        has_metrics = float((r.confidence_features or {}).get("has_metrics", 0.0)) >= 0.5
        passes_sig = has_metrics or sig >= threshold
        if not r.abstained and passes_sig:
            kept_ans.append(r)

    n_ans = len(ans_recs)
    n_kept = len(kept_ans)
    correct_kept = sum(1 for r in kept_ans if r.correctness is not None and r.correctness.passed)
    coverage = round(n_kept / n_ans, 6) if n_ans else 0.0
    false_abs = round(1.0 - coverage, 6) if n_ans else 0.0
    sel_acc = round(correct_kept / n_kept, 6) if n_kept else 1.0
    sel_risk = round(1.0 - sel_acc, 6) if n_kept else 0.0
    overall_corr = round(correct_kept / n_ans, 6) if n_ans else 0.0

    abs_hits = 0
    for r in abs_recs:
        sig = extract_confidence_signal(r, signal_key=signal_key)
        has_metrics = float((r.confidence_features or {}).get("has_metrics", 0.0)) >= 0.5
        would_abstain = r.abstained or (not has_metrics and sig < threshold)
        if would_abstain or (r.category == "false_premise" and r.premise_handled is True):
            abs_hits += 1
    abs_acc = round(abs_hits / len(abs_recs), 6) if abs_recs else 1.0

    return RiskCoveragePoint(
        threshold=round(float(threshold), 8),
        coverage=coverage,
        false_abstention_rate=false_abs,
        selective_accuracy=sel_acc,
        selective_risk=sel_risk,
        answer_correctness=overall_corr,
        abstention_accuracy=abs_acc,
        answered_n=n_kept,
        answerable_n=n_ans,
    )


def compute_aurc(points: list[RiskCoveragePoint]) -> float:
    """Compute Area Under the Risk-Coverage curve (lower is better) by trapezoidal rule."""
    if not points:
        return 0.0
    # Aggregate best (lowest) risk at each distinct coverage and anchor at (0.0, 0.0)
    by_cov: dict[float, float] = {}
    for pt in points:
        prev = by_cov.get(pt.coverage)
        if prev is None or pt.selective_risk < prev:
            by_cov[pt.coverage] = pt.selective_risk
    ordered = sorted(by_cov.items(), key=lambda kv: kv[0])
    if ordered[0][0] > 0.0:
        ordered.insert(0, (0.0, 0.0))
    area = 0.0
    for (c0, r0), (c1, r1) in itertools.pairwise(ordered):
        area += 0.5 * (r0 + r1) * (c1 - c0)
    return round(area, 6)


def select_operating_point(
    points: list[RiskCoveragePoint],
    *,
    target_selective_accuracy: float = 0.45,
    min_abstention_accuracy: float = 0.90,
) -> tuple[RiskCoveragePoint, str]:
    """Select threshold maximizing coverage s.t. selective accuracy >= target and abstention ok."""
    eligible = [
        p
        for p in points
        if p.answered_n > 0
        and p.abstention_accuracy >= min_abstention_accuracy
        and p.selective_accuracy >= target_selective_accuracy
    ]
    if eligible:
        chosen = max(eligible, key=lambda p: (p.coverage, p.selective_accuracy, p.threshold))
        rule = (
            f"maximize coverage subject to selective_accuracy >= {target_selective_accuracy:.2f} "
            f"and abstention_accuracy >= {min_abstention_accuracy:.2f}"
        )
        return chosen, rule

    fallback_pool = [
        p for p in points if p.answered_n > 0 and p.abstention_accuracy >= min_abstention_accuracy
    ]
    if not fallback_pool:
        fallback_pool = [p for p in points if p.answered_n > 0] or points
    # Maximize answer_correctness * selective_accuracy with coverage tie-break
    chosen = max(
        fallback_pool,
        key=lambda p: (
            round(p.answer_correctness * p.selective_accuracy, 6),
            p.coverage,
            p.threshold,
        ),
    )
    rule = (
        f"fallback maximize correctness*selective_accuracy subject to "
        f"abstention_accuracy >= {min_abstention_accuracy:.2f}"
    )
    return chosen, rule


def run_risk_coverage_sweep(
    records: list[PerQueryRecord],
    *,
    signal_key: str = "top_rerank_prob",
    thresholds: list[float] | None = None,
    target_selective_accuracy: float = 0.45,
    min_abstention_accuracy: float = 0.90,
    figure_out: Path | None = None,
) -> dict[str, Any]:
    """Sweep confidence thresholds, compute AURC, choose operating point, and optionally plot."""
    if thresholds is None:
        raw_vals = sorted(
            {
                0.0,
                1e-6,
                5e-6,
                1e-5,
                5e-5,
                1e-4,
                2e-4,
                5e-4,
                1e-3,
                2e-3,
                5e-3,
                0.01,
                0.02,
                0.05,
                0.1,
                0.2,
                0.5,
                *(
                    extract_confidence_signal(r, signal_key=signal_key)
                    for r in records
                    if r.category in ANSWERABLE_CATEGORIES
                ),
            }
        )
        thresholds = raw_vals

    points = [evaluate_threshold(records, threshold=t, signal_key=signal_key) for t in thresholds]
    aurc = compute_aurc(points)
    chosen, rule = select_operating_point(
        points,
        target_selective_accuracy=target_selective_accuracy,
        min_abstention_accuracy=min_abstention_accuracy,
    )

    if figure_out is not None:
        figure_out.parent.mkdir(parents=True, exist_ok=True)
        cov_sorted = sorted(points, key=lambda p: (p.coverage, p.selective_risk))
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=160)
        ax.plot(
            [p.coverage for p in cov_sorted],
            [p.selective_risk for p in cov_sorted],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=f"Risk-Coverage (AURC={aurc:.4f})",
        )
        ax.scatter(
            [chosen.coverage],
            [chosen.selective_risk],
            color="crimson",
            s=70,
            zorder=5,
            label=(
                f"Chosen tau={chosen.threshold:.6g} "
                f"(cov={chosen.coverage:.2f}, sel_acc={chosen.selective_accuracy:.2f})"
            ),
        )
        ax.set_xlabel("Coverage (1 - False Abstention Rate)")
        ax.set_ylabel("Selective Risk (1 - Selective Accuracy)")
        ax.set_title("DEV Risk-Coverage Curve (Confidence Threshold Sweep)")
        ax.set_xlim(0.0, 1.05)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(figure_out)
        plt.close(fig)

    return {
        "schema_version": "1.0",
        "kind": "risk_coverage_sweep",
        "phase": "Z3.4",
        "git_sha": get_git_sha(),
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "signal_key": signal_key,
        "n_records": len(records),
        "aurc": aurc,
        "max_coverage": max((p.coverage for p in points), default=0.0),
        "selection_rule": rule,
        "chosen_tau": chosen.threshold,
        "chosen_point": {
            "threshold": chosen.threshold,
            "coverage": chosen.coverage,
            "false_abstention_rate": chosen.false_abstention_rate,
            "selective_accuracy": chosen.selective_accuracy,
            "selective_risk": chosen.selective_risk,
            "answer_correctness": chosen.answer_correctness,
            "abstention_accuracy": chosen.abstention_accuracy,
            "answered_n": chosen.answered_n,
            "answerable_n": chosen.answerable_n,
        },
        "points": [
            {
                "threshold": p.threshold,
                "coverage": p.coverage,
                "false_abstention_rate": p.false_abstention_rate,
                "selective_accuracy": p.selective_accuracy,
                "selective_risk": p.selective_risk,
                "answer_correctness": p.answer_correctness,
                "abstention_accuracy": p.abstention_accuracy,
                "answered_n": p.answered_n,
                "answerable_n": p.answerable_n,
            }
            for p in points
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute DEV risk-coverage curve & operating tau.")
    parser.add_argument("--per-query", type=Path, required=True, help="Per-query JSONL path")
    parser.add_argument("--signal", default="top_rerank_prob", help="Confidence feature name")
    parser.add_argument("--target-selective-accuracy", type=float, default=0.45)
    parser.add_argument("--min-abstention-accuracy", type=float, default=0.90)
    parser.add_argument("--out", type=Path, default=Path("reports/evals/z3_risk_coverage_dev.json"))
    parser.add_argument(
        "--figure-out", type=Path, default=Path("reports/figures/z3_risk_coverage_dev.png")
    )
    args = parser.parse_args(argv)

    rows = [
        PerQueryRecord.model_validate_json(line)
        for line in args.per_query.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = run_risk_coverage_sweep(
        rows,
        signal_key=args.signal,
        target_selective_accuracy=args.target_selective_accuracy,
        min_abstention_accuracy=args.min_abstention_accuracy,
        figure_out=args.figure_out,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["chosen_point"], indent=2))
    print(f"AURC={report['aurc']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
