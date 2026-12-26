#!/usr/bin/env python3
"""Rescore a raw v2.5 (`c469acb`) run under frozen v2.6 evaluation rules.

Preserves original `c469acb` generated answers, retrieved chunks, and `git_sha`, while applying:
- `RETRIEVAL_SCORED_CATEGORIES` (excluding `metrics` from chunk retrieval metrics)
- `deterministic_timeline_v1` in code for `timeline` items
- `correctness_v3` on isolated `vertex/gemini-3.1-flash-lite` for non-timeline answered items
- `is_failure_abstention` (tool/provider/schema/cutoff/timeout failures score 0.0 on abstention
  and fail RBAC)
- Explicit `v25_metrics_timeout_qids` list for any `metrics` row hitting c469acb's fixed 3s limit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.judges.correctness import (  # noqa: E402
    CORRECTNESS_PROMPT_VERSION,
    judge_answer_correctness,
    score_timeline_item_correctness,
)
from evals.metrics import (  # noqa: E402
    TIMELINE_SCORER_VERSION,
    RetrievedEvalChunk,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from evals.review_cli import load_jsonl_items  # noqa: E402
from evals.run_eval import _compute_report  # noqa: E402
from evals.schemas import (  # noqa: E402
    ANSWERABLE_CATEGORIES,
    RETRIEVAL_SCORED_CATEGORIES,
    GoldenItem,
    JudgeVerdictRecord,
    PerQueryRecord,
)

from gdelt_intel.config import Settings  # noqa: E402
from gdelt_intel.llm import PricingCatalog, build_judge_llm_client  # noqa: E402


def _load_records(path: Path) -> list[PerQueryRecord]:
    return [
        PerQueryRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def _rescore_async(args: argparse.Namespace) -> dict[str, Any]:
    raw_report = json.loads(args.raw_report.read_text(encoding="utf-8"))
    raw_pq = Path(args.raw_per_query or raw_report["per_query_file"])
    records = _load_records(raw_pq)
    items_by_qid = {it.qid: it for it in load_jsonl_items(args.dataset)}

    cfg = Settings()
    judge_llm = build_judge_llm_client(cfg)
    catalog = PricingCatalog.load()
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    judge_cost_total = [0.0]

    async def _rescore_one(rec: PerQueryRecord) -> PerQueryRecord:
        item: GoldenItem = items_by_qid[rec.qid]
        updates: dict[str, Any] = {}

        # Null out retrieval metrics on non-retrieval categories (e.g. `metrics`).
        if rec.category not in RETRIEVAL_SCORED_CATEGORIES:
            updates["recall_at_5"] = None
            updates["hit_at_5"] = None
            updates["mrr_at_10"] = None
            updates["ndcg_at_10"] = None
            updates["context_precision_at_5"] = None
            updates["per_hop_recall_at_5"] = None
            updates["per_hop_recall_at_10"] = None
        elif rec.recall_at_5 is None and rec.retrieved_doc_ids:
            # Keep original if already computed; only recompute if missing.
            eval_chunks = [
                RetrievedEvalChunk(
                    chunk_id=cid,
                    doc_id=did,
                    tenant_id=tr.split(":")[0] if ":" in tr else "global_public",
                    access_role=tr.split(":")[1] if ":" in tr else "public",
                    text="",
                )
                for cid, did, tr in zip(
                    rec.retrieved_chunk_ids,
                    rec.retrieved_doc_ids,
                    rec.retrieved_tenants_roles,
                    strict=False,
                )
            ]
            updates["recall_at_5"] = recall_at_k(eval_chunks, item.gold_spans, k=5)
            updates["hit_at_5"] = hit_at_k(eval_chunks, item.gold_spans, k=5)
            updates["mrr_at_10"] = mrr_at_k(eval_chunks, item.gold_spans, k=10)
            updates["ndcg_at_10"] = ndcg_at_k(eval_chunks, item.gold_spans, k=10)

        # Normalize tool/timeout error booleans consistently with v2.6.
        if (
            rec.abstain_reason == "tool_server_unavailable"
            or rec.abstain_reason_type == "tool_error"
        ):
            updates["tool_error"] = True
        if rec.abstain_reason == "run_timeout":
            updates["timeout_error"] = True

        # Re-score correctness with v2.6 rules (`deterministic_timeline_v1` + `correctness_v3`).
        if rec.category in ANSWERABLE_CATEGORIES and not rec.abstained:
            det_tl = score_timeline_item_correctness(item, rec.answer_text)
            if det_tl is not None:
                updates["correctness"] = det_tl
            else:
                async with sem:
                    async with lock:
                        if judge_cost_total[0] >= args.max_judge_cost_usd:
                            raise RuntimeError(
                                f"Rescore judge cost ${judge_cost_total[0]:.4f} "
                                f"reached cap ${args.max_judge_cost_usd:.4f}"
                            )
                    c_out, c_usage = await judge_answer_correctness(
                        judge_llm,
                        question=item.question,
                        answer=rec.answer_text,
                        expected_claims=item.expected_claims,
                    )
                    c_cost = catalog.compute_cost_usd(c_usage, provider=cfg.judge_provider)
                    async with lock:
                        judge_cost_total[0] += c_cost
                    updates["correctness"] = JudgeVerdictRecord(
                        passed=c_out.correct,
                        reason=c_out.reason,
                        prompt_version=CORRECTNESS_PROMPT_VERSION,
                        usage=c_usage,
                    )
                    updates["judge_cost_usd"] = round(rec.judge_cost_usd + c_cost, 10)
        return rec.model_copy(update=updates)

    rescored_records = list(await asyncio.gather(*(_rescore_one(r) for r in records)))

    metrics_timeout_qids = [
        r.qid
        for r in rescored_records
        if r.category == "metrics"
        and (
            r.tool_error
            or r.timeout_error
            or r.abstain_reason in {"tool_server_unavailable", "run_timeout"}
            or r.abstain_reason_type in {"tool_error", "timeout"}
        )
    ]

    run_id = str(raw_report["run_id"])
    split = str(raw_report["dataset"]["split"])
    snap_id = str(raw_report["corpus"]["snapshot_id"])
    corpus_stats = dict(raw_report["corpus"])
    corpus_stats.setdefault("database_name", args.database_name)

    pq_out = args.out_dir / "per_query" / f"{run_id}.jsonl"
    pq_out.parent.mkdir(parents=True, exist_ok=True)
    pq_out.write_text(
        "\n".join(r.model_dump_json() for r in rescored_records) + "\n",
        encoding="utf-8",
    )

    timeouts_used = {
        "db_statement_timeout_ms": args.db_statement_timeout_ms,
        "mcp_tool_timeout_sec": args.mcp_tool_timeout_sec,
        "llm_timeout_sec": args.llm_timeout_sec,
        "harness_run_timeout_sec": args.harness_run_timeout_sec,
    }
    rescore_cfg = cfg.model_copy(
        update={
            "llm_provider": str(
                raw_report.get("config", {}).get("models", {}).get("provider", "vertex")
            ),
            "llm_model": str(raw_report["environment"]["llm_model"]),
            **timeouts_used,
        }
    )
    rep = _compute_report(
        run_id=run_id,
        pipeline_version=str(raw_report["version"]),
        split=split,
        snapshot_id=snap_id,
        dataset_name=str(raw_report["dataset"].get("name", "golden_v2")),
        dataset_version=str(raw_report["dataset"].get("version", "2.0.0")),
        dataset_sha=str(raw_report["dataset"]["sha256"]),
        corpus_stats={k: v for k, v in corpus_stats.items() if k != "snapshot_id"},
        settings=rescore_cfg,
        llm_model=str(raw_report["environment"]["llm_model"]),
        judge_model=judge_llm.model_name,
        tpr_tnr=None,
        records=rescored_records,
        per_query_rel_path=str(pq_out),
    )
    rep_dict = rep.model_dump(mode="json")
    # Preserve the actual c469acb commit SHA, config_summary, and original agent_stats metadata.
    rep_dict["git_sha"] = str(raw_report["git_sha"])
    rep_dict["config_hash"] = str(raw_report.get("config_hash") or rep_dict["config_hash"])
    if isinstance(raw_report.get("config_summary"), dict):
        rep_dict["config_summary"] = dict(raw_report["config_summary"])
    rep_dict["scored_with_v26_rules"] = True
    rep_dict["v26_scorer_versions"] = {
        "correctness": CORRECTNESS_PROMPT_VERSION,
        "timeline_correctness": TIMELINE_SCORER_VERSION,
    }
    rep_dict["v25_metrics_timeout_qids"] = metrics_timeout_qids
    rep_dict["rescore_judge_cost_usd"] = round(judge_cost_total[0], 6)
    raw_agent_stats = dict(raw_report.get("agent_stats") or {})
    raw_agent_stats.update(
        {
            "provider_error_queries": rep.metrics.provider_error_queries,
            "schema_error_queries": rep.metrics.schema_error_queries,
            "tool_error_queries": rep.metrics.tool_error_queries,
            "timeout_error_queries": rep.metrics.timeout_error_queries,
            "failed_abstention_queries": rep.metrics.failed_abstention_queries,
            "rbac_failed_queries": rep.metrics.rbac_failed_queries,
            "intent_fallback_queries": rep.metrics.intent_fallback_queries,
            "cutoff_queries": rep.metrics.cutoff_queries,
            "refusal_queries": rep.metrics.refusal_queries,
        }
    )
    rep_dict["agent_stats"] = raw_agent_stats
    if raw_report.get("partial") or raw_agent_stats.get("stopped_early_cost_cap"):
        rep_dict["partial"] = True

    out_path = args.out_dir / f"{run_id}.json"
    out_path.write_text(json.dumps(rep_dict, indent=2) + "\n", encoding="utf-8")
    return {"report_path": str(out_path), "report": rep_dict}


def main() -> int:
    parser = argparse.ArgumentParser(description="Rescore a raw c469acb v2.5 run with v2.6 rules.")
    parser.add_argument("--raw-report", type=Path, required=True)
    parser.add_argument("--raw-per-query", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("evals/results/smoke"))
    parser.add_argument("--database-name", type=str, required=True)
    parser.add_argument("--max-judge-cost-usd", type=float, default=0.25)
    parser.add_argument("--db-statement-timeout-ms", type=int, default=15000)
    parser.add_argument("--mcp-tool-timeout-sec", type=float, default=20.0)
    parser.add_argument("--llm-timeout-sec", type=int, default=120)
    parser.add_argument("--harness-run-timeout-sec", type=int, default=180)
    args = parser.parse_args()
    out = asyncio.run(_rescore_async(args))
    rep = out["report"]
    print(
        json.dumps(
            {
                "report_path": out["report_path"],
                "git_sha": rep["git_sha"],
                "database_name": rep["corpus"].get("database_name"),
                "answer_correctness": rep["metrics"]["answer_correctness"],
                "abstention_accuracy": rep["metrics"]["abstention_accuracy"],
                "recall_at_5": rep["metrics"]["recall_at_5"],
                "rbac_leak_count": rep["metrics"]["rbac_leak_count"],
                "v25_metrics_timeout_qids": rep["v25_metrics_timeout_qids"],
                "rescore_judge_cost_usd": rep["rescore_judge_cost_usd"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
