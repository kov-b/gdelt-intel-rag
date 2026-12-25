#!/usr/bin/env python3
"""Deterministically rescore committed golden_v2.0.0 per-query traces under post-PR-#15
retrieval scoring (`RETRIEVAL_SCORED_CATEGORIES`, excluding SQL-aggregate `metrics` rows).

Zero LLM calls ($0.00). Leaves all original immutable `evals/results/*.json` reports untouched
and writes a separate summary to `reports/evals/golden_v20_retrieval_excl_metrics.json`
so future runs using `RETRIEVAL_SCORED_CATEGORIES` compare apples-to-apples without mixing
old (incl. `metrics`) and new (excl. `metrics`) retrieval numbers (see DEV-011).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from evals.run_eval import compute_paired_comparison
from evals.schemas import ANSWERABLE_CATEGORIES, RETRIEVAL_SCORED_CATEGORIES, PerQueryRecord
from evals.stats import bootstrap_mean_ci

REPO_ROOT = Path(__file__).resolve().parent.parent


def _rescore_run(per_query_path: Path, report_path: Path) -> dict[str, Any]:
    raw_rep = json.loads(report_path.read_text(encoding="utf-8"))
    records = [
        PerQueryRecord.model_validate_json(line)
        for line in per_query_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ans_recs = [r for r in records if r.category in ANSWERABLE_CATEGORIES]
    ret_recs = [r for r in records if r.category in RETRIEVAL_SCORED_CATEGORIES]
    met_recs = [r for r in records if r.category == "metrics"]

    r5_vals = [r.recall_at_5 or 0.0 for r in ret_recs]
    hit5_vals = [r.hit_at_5 or 0.0 for r in ret_recs]
    mrr10_vals = [r.mrr_at_10 or 0.0 for r in ret_recs]
    ndcg10_vals = [r.ndcg_at_10 or 0.0 for r in ret_recs]
    cp5_vals = [r.context_precision_at_5 or 0.0 for r in ret_recs]

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 6)

    return {
        "source_report": report_path.relative_to(REPO_ROOT).as_posix(),
        "source_per_query": per_query_path.relative_to(REPO_ROOT).as_posix(),
        "run_id": raw_rep["run_id"],
        "version": raw_rep["version"],
        "split": raw_rep["dataset"]["split"],
        "dataset_version": raw_rep["dataset"]["version"],
        "answerable_n": len(ans_recs),
        "retrieval_scored_n": len(ret_recs),
        "excluded_metrics_n": len(met_recs),
        "retrieval_metrics_excl_metrics": {
            "recall_at_5": _mean(r5_vals),
            "hit_at_5": _mean(hit5_vals),
            "mrr_at_10": _mean(mrr10_vals),
            "ndcg_at_10": _mean(ndcg10_vals),
            "context_precision_at_5": _mean(cp5_vals),
        },
        "ci95_excl_metrics": {
            "recall_at_5": list(bootstrap_mean_ci(r5_vals)),
            "hit_at_5": list(bootstrap_mean_ci(hit5_vals)),
            "mrr_at_10": list(bootstrap_mean_ci(mrr10_vals)),
        },
        "unchanged_non_retrieval_metrics": {
            "answer_correctness": raw_rep["metrics"]["answer_correctness"],
            "false_abstention_rate": raw_rep["metrics"]["false_abstention_rate"],
            "coverage": raw_rep["metrics"]["coverage"],
            "selective_accuracy": raw_rep["metrics"]["selective_accuracy"],
            "abstention_accuracy": raw_rep["metrics"]["abstention_accuracy"],
            "rbac_leak_count": raw_rep["metrics"]["rbac_leak_count"],
        },
    }


def main() -> int:
    pq_dir = REPO_ROOT / "evals/results/per_query"
    res_dir = REPO_ROOT / "evals/results"
    v02c_dev_pq = pq_dir / "v0.2c_tuned_rag_dev__2026-12-21T20-53-26Z.jsonl"
    v02c_dev_rep = res_dir / "v0.2c_tuned_rag_dev__2026-12-21T20-53-26Z.json"
    v25_dev_pq = pq_dir / "v2.5_agent_mcp_dev__2026-12-24T03-15-01Z.jsonl"
    v25_dev_rep = res_dir / "v2.5_agent_mcp_dev__2026-12-24T03-15-01Z.json"
    v25_test_pq = pq_dir / "v2.5_agent_mcp__2026-12-24T05-46-26Z.jsonl"
    v25_test_rep = res_dir / "v2.5_agent_mcp__2026-12-24T05-46-26Z.json"

    v25_dev_records = [
        PerQueryRecord.model_validate_json(line)
        for line in v25_dev_pq.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    paired_dev = compute_paired_comparison(v02c_dev_pq, v25_dev_records)
    paired_dev["baseline_file"] = v02c_dev_pq.relative_to(REPO_ROOT).as_posix()

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "retrieval_rescore",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "deviation_ref": "DEV-011",
        "scoring_rule": "RETRIEVAL_SCORED_CATEGORIES = ANSWERABLE_CATEGORIES - {'metrics'}",
        "comparability_rule": (
            "Do NOT compare pre-PR-#15 old retrieval scores (which included SQL-aggregate "
            "metrics rows in retrieval denominators as 0.0) against these post-PR-#15 scores."
        ),
        "runs": {
            "v02c_dev": _rescore_run(v02c_dev_pq, v02c_dev_rep),
            "v25_dev": _rescore_run(v25_dev_pq, v25_dev_rep),
            "v25_test": _rescore_run(v25_test_pq, v25_test_rep),
        },
        "paired_dev_v02c_to_v25_excl_metrics": paired_dev,
    }

    out_path = REPO_ROOT / "reports/evals/golden_v20_retrieval_excl_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(REPO_ROOT)}")
    for k, r in payload["runs"].items():
        rm = r["retrieval_metrics_excl_metrics"]
        print(
            f"  {k} (ret_n={r['retrieval_scored_n']}, excl_metrics={r['excluded_metrics_n']}): "
            f"r@5={rm['recall_at_5']}, hit@5={rm['hit_at_5']}, "
            f"mrr@10={rm['mrr_at_10']}, ndcg@10={rm['ndcg_at_10']}"
        )
    print(
        f"  paired DEV v0.2c->v2.5 (matched_retrieval_n={paired_dev['matched_retrieval_n']}): "
        f"r@5_delta={paired_dev['recall_at_5_delta']} CI={paired_dev['recall_at_5_ci95']}, "
        f"mrr_delta={paired_dev['mrr_at_10_delta']}, mcnemar_p={paired_dev['hit_at_5_mcnemar_p']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
