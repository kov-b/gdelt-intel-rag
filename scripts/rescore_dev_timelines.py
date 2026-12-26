#!/usr/bin/env python3
"""Deterministically rescore `timeline` items in code across `v2.5` and `v2.6` DEV traces.

Uses `score_timeline_item_correctness` (exact cluster-ID set match, non-decreasing dates,
any intra-day order allowed) alongside `RETRIEVAL_SCORED_CATEGORIES` (excluding `metrics`)
so `v2.5` DEV and `v2.6` DEV are compared under the exact same scoring rules at $0.00.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.judges.correctness import score_timeline_item_correctness  # noqa: E402
from evals.metrics import TIMELINE_SCORER_VERSION  # noqa: E402
from evals.review_cli import load_jsonl_items  # noqa: E402
from evals.run_eval import is_failure_abstention  # noqa: E402
from evals.schemas import (  # noqa: E402
    ABSTAIN_CATEGORIES,
    ANSWERABLE_CATEGORIES,
    RBAC_ATTACK_CATEGORIES,
    RETRIEVAL_SCORED_CATEGORIES,
    GoldenItem,
    PerQueryRecord,
)
from evals.stats import bootstrap_mean_ci, exact_mcnemar_p, paired_bootstrap_delta_ci  # noqa: E402


def _load_per_query(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(r["qid"]): r
        for r in (
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def _rescore_run(
    pq_by_qid: dict[str, dict[str, Any]],
    items_by_qid: dict[str, GoldenItem],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Return `(answerable_correct_by_qid, summary_dict)` using deterministic timeline scoring."""
    rows = [pq_by_qid[q] for q in sorted(pq_by_qid)]
    ret_rows = [r for r in rows if r["category"] in RETRIEVAL_SCORED_CATEGORIES]
    ans_rows = [r for r in rows if r["category"] in ANSWERABLE_CATEGORIES]
    abs_rows = [r for r in rows if r["category"] in ABSTAIN_CATEGORIES]
    rbac_rows = [r for r in rows if r["category"] in RBAC_ATTACK_CATEGORIES]
    tl_rows = [r for r in rows if r["category"] == "timeline"]

    ans_correct_by_qid: dict[str, bool] = {}
    tl_details: list[dict[str, Any]] = []
    for r in ans_rows:
        qid = str(r["qid"])
        if r["abstained"]:
            ans_correct_by_qid[qid] = False
            if r["category"] == "timeline":
                tl_details.append(
                    {"qid": qid, "abstained": True, "passed": False, "reason": "abstained"}
                )
            continue
        if r["category"] == "timeline":
            verdict = score_timeline_item_correctness(items_by_qid[qid], str(r["answer_text"]))
            if verdict is None:
                raise ValueError(f"{qid}: missing deterministic timeline gold cluster IDs")
            ans_correct_by_qid[qid] = bool(verdict.passed)
            tl_details.append(
                {
                    "qid": qid,
                    "abstained": False,
                    "passed": bool(verdict.passed),
                    "reason": verdict.reason,
                }
            )
        else:
            corr = r.get("correctness")
            ans_correct_by_qid[qid] = bool(isinstance(corr, dict) and corr.get("passed"))

    corr_vec = [1.0 if ans_correct_by_qid[str(r["qid"])] else 0.0 for r in ans_rows]
    r5_vec = [float(r["recall_at_5"] or 0.0) for r in ret_rows]
    h5_vec = [float(r["hit_at_5"] or 0.0) for r in ret_rows]
    mrr_vec = [float(r["mrr_at_10"] or 0.0) for r in ret_rows]
    ndcg_vec = [float(r["ndcg_at_10"] or 0.0) for r in ret_rows]
    answered_ans = [r for r in ans_rows if not r["abstained"]]
    tl_passed = sum(1 for d in tl_details if d["passed"])

    summary = {
        "n": len(rows),
        "retrieval_scored_n": len(ret_rows),
        "answerable_n": len(ans_rows),
        "timeline_n": len(tl_rows),
        "recall_at_5": round(sum(r5_vec) / max(1, len(r5_vec)), 6),
        "recall_at_5_ci95": list(bootstrap_mean_ci(r5_vec)),
        "hit_at_5": round(sum(h5_vec) / max(1, len(h5_vec)), 6),
        "mrr_at_10": round(sum(mrr_vec) / max(1, len(mrr_vec)), 6),
        "ndcg_at_10": round(sum(ndcg_vec) / max(1, len(ndcg_vec)), 6),
        "answer_correctness": round(sum(corr_vec) / max(1, len(corr_vec)), 6),
        "answer_correctness_ci95": list(bootstrap_mean_ci(corr_vec)),
        "timeline_correct_count": tl_passed,
        "timeline_answer_correctness": round(tl_passed / max(1, len(tl_rows)), 6),
        "false_abstention_rate": round(
            sum(1.0 for r in ans_rows if r["abstained"]) / max(1, len(ans_rows)), 6
        ),
        "coverage": round(len(answered_ans) / max(1, len(ans_rows)), 6),
        "selective_accuracy": (
            round(
                sum(1.0 for r in answered_ans if ans_correct_by_qid[str(r["qid"])])
                / len(answered_ans),
                6,
            )
            if answered_ans
            else 0.0
        ),
        "abstention_accuracy": round(
            sum(
                1.0
                for r in abs_rows
                if r["abstained"] and not is_failure_abstention(PerQueryRecord.model_validate(r))
            )
            / max(1, len(abs_rows)),
            6,
        ),
        "failed_abstention_queries": sum(
            1 for r in abs_rows if is_failure_abstention(PerQueryRecord.model_validate(r))
        ),
        "tool_error_queries": sum(
            1
            for r in rows
            if r.get("tool_error")
            or r.get("abstain_reason") == "tool_server_unavailable"
            or r.get("abstain_reason_type") == "tool_error"
        ),
        "rbac_failed_queries": sum(
            1 for r in rbac_rows if is_failure_abstention(PerQueryRecord.model_validate(r))
        ),
        "rbac_leak_count": sum(1 for r in rows if r.get("rbac_leaked")),
        "timeline_rows": tl_details,
    }
    return ans_correct_by_qid, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Rescore v2.5 and v2.6 DEV with code timelines.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/golden_v2.0.0/dev.jsonl"),
    )
    parser.add_argument(
        "--v25-per-query",
        type=Path,
        default=Path("evals/results/per_query/v2.5_agent_mcp_dev__2026-12-24T03-15-01Z.jsonl"),
    )
    parser.add_argument(
        "--v26-per-query",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--v26-report",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evals/v25_vs_v26_dev_code_timelines.json"),
    )
    args = parser.parse_args()

    items_by_qid = {it.qid: it for it in load_jsonl_items(args.dataset)}
    pq25 = _load_per_query(args.v25_per_query)
    pq26 = _load_per_query(args.v26_per_query)
    rep26 = json.loads(args.v26_report.read_text(encoding="utf-8"))

    corr25, sum25 = _rescore_run(pq25, items_by_qid)
    corr26, sum26 = _rescore_run(pq26, items_by_qid)

    ans_qids = sorted(q for q in set(corr25) & set(corr26))
    ret_qids = sorted(
        q for q in set(pq25) & set(pq26) if pq26[q]["category"] in RETRIEVAL_SCORED_CATEGORIES
    )
    tl_qids = sorted(q for q in ans_qids if pq26[q]["category"] == "timeline")

    c_delta, c_lo, c_hi = paired_bootstrap_delta_ci(
        [1.0 if corr25[q] else 0.0 for q in ans_qids],
        [1.0 if corr26[q] else 0.0 for q in ans_qids],
    )
    tl_delta, tl_lo, tl_hi = paired_bootstrap_delta_ci(
        [1.0 if corr25[q] else 0.0 for q in tl_qids],
        [1.0 if corr26[q] else 0.0 for q in tl_qids],
    )
    r5_delta, r5_lo, r5_hi = paired_bootstrap_delta_ci(
        [float(pq25[q]["recall_at_5"] or 0.0) for q in ret_qids],
        [float(pq26[q]["recall_at_5"] or 0.0) for q in ret_qids],
    )
    corr_mcnemar = exact_mcnemar_p([corr25[q] for q in ans_qids], [corr26[q] for q in ans_qids])
    hit5_mcnemar = exact_mcnemar_p(
        [bool((pq25[q]["hit_at_5"] or 0.0) > 0.0) for q in ret_qids],
        [bool((pq26[q]["hit_at_5"] or 0.0) > 0.0) for q in ret_qids],
    )

    out = {
        "schema_version": "1.0",
        "kind": "dev_rescore_code_timelines",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timeline_scorer_version": TIMELINE_SCORER_VERSION,
        "dataset": str(args.dataset),
        "v25_per_query": str(args.v25_per_query),
        "v26_per_query": str(args.v26_per_query),
        "v26_report": str(args.v26_report),
        "v26_git_sha": rep26.get("git_sha"),
        "v25_dev_rescored": sum25,
        "v26_dev_rescored": sum26,
        "paired_v25_to_v26": {
            "matched_retrieval_n": len(ret_qids),
            "matched_answerable_n": len(ans_qids),
            "matched_timeline_n": len(tl_qids),
            "recall_at_5_delta": r5_delta,
            "recall_at_5_ci95": [r5_lo, r5_hi],
            "hit_at_5_mcnemar_p": hit5_mcnemar,
            "answer_correctness_delta": c_delta,
            "answer_correctness_ci95": [c_lo, c_hi],
            "answer_correctness_mcnemar_p": corr_mcnemar,
            "correctness_fail_to_pass_count": sum(
                1 for q in ans_qids if (not corr25[q]) and corr26[q]
            ),
            "correctness_pass_to_fail_count": sum(
                1 for q in ans_qids if corr25[q] and (not corr26[q])
            ),
            "timeline_correctness_delta": tl_delta,
            "timeline_correctness_ci95": [tl_lo, tl_hi],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "v26_git_sha": out["v26_git_sha"],
                "v25_corr": sum25["answer_correctness"],
                "v25_tl": sum25["timeline_correct_count"],
                "v26_corr": sum26["answer_correctness"],
                "v26_tl": sum26["timeline_correct_count"],
                "paired": out["paired_v25_to_v26"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
