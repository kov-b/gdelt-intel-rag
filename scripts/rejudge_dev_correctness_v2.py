#!/usr/bin/env python3
"""Rejudge saved v2.5 and v2.6 DEV answers using `correctness_v2` on Vertex Gemini 3.1 Flash Lite.

Preserves all retrieved chunks, generated answers, and RBAC checks unchanged. Scores:
- `timeline` rows deterministically in code (`deterministic_timeline_v1`)
- non-timeline answered rows via `correctness_v2` (ISO codes: CA=Canada, IN=India, DE=Germany)
- abstention / RBAC rows via `is_failure_abstention` (tool/provider/schema/cutoff/timeout failures
  never count as correct abstentions or RBAC passes)
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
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
from evals.metrics import TIMELINE_SCORER_VERSION  # noqa: E402
from evals.review_cli import load_jsonl_items  # noqa: E402
from evals.run_eval import is_failure_abstention  # noqa: E402
from evals.schemas import (  # noqa: E402
    ABSTAIN_CATEGORIES,
    ANSWERABLE_CATEGORIES,
    RBAC_ATTACK_CATEGORIES,
    GoldenItem,
    JudgeVerdictRecord,
    PerQueryRecord,
)
from evals.stats import bootstrap_mean_ci, exact_mcnemar_p, paired_bootstrap_delta_ci  # noqa: E402

from gdelt_intel.config import Settings  # noqa: E402
from gdelt_intel.llm import PricingCatalog, build_judge_llm_client  # noqa: E402


def _load_records(path: Path) -> list[PerQueryRecord]:
    return [
        PerQueryRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def _rejudge_run(
    *,
    label: str,
    records: list[PerQueryRecord],
    items_by_qid: dict[str, GoldenItem],
    judge_llm: Any,
    catalog: PricingCatalog,
    judge_provider: str,
    max_cost_usd: float,
    running_cost: list[float],
) -> tuple[dict[str, bool], dict[str, Any]]:
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    verdicts_by_qid: dict[str, JudgeVerdictRecord] = {}
    flips: list[dict[str, Any]] = []

    async def _score(rec: PerQueryRecord) -> None:
        if rec.category not in ANSWERABLE_CATEGORIES or rec.abstained:
            return
        item = items_by_qid[rec.qid]
        det_tl = score_timeline_item_correctness(item, rec.answer_text)
        if det_tl is not None:
            verdicts_by_qid[rec.qid] = det_tl
            return
        async with sem:
            async with lock:
                if running_cost[0] >= max_cost_usd:
                    raise RuntimeError(
                        f"Rejudge cost ${running_cost[0]:.4f} reached cap ${max_cost_usd:.4f}"
                    )
            out, usage = await judge_answer_correctness(
                judge_llm,
                question=item.question,
                answer=rec.answer_text,
                expected_claims=item.expected_claims,
            )
            cost = catalog.compute_cost_usd(usage, provider=judge_provider)
            async with lock:
                running_cost[0] += cost
            new_v = JudgeVerdictRecord(
                passed=out.correct,
                reason=out.reason,
                prompt_version=CORRECTNESS_PROMPT_VERSION,
                usage=usage,
            )
            verdicts_by_qid[rec.qid] = new_v
            old_passed = bool(rec.correctness.passed) if rec.correctness is not None else None
            if old_passed != new_v.passed:
                flips.append(
                    {
                        "qid": rec.qid,
                        "category": rec.category,
                        "old_passed": old_passed,
                        "old_reason": rec.correctness.reason if rec.correctness else "",
                        "new_passed": new_v.passed,
                        "new_reason": new_v.reason,
                    }
                )

    await asyncio.gather(*(_score(r) for r in records))

    ans_recs = [r for r in records if r.category in ANSWERABLE_CATEGORIES]
    abs_recs = [r for r in records if r.category in ABSTAIN_CATEGORIES]
    rbac_recs = [r for r in records if r.category in RBAC_ATTACK_CATEGORIES]

    ans_correct: dict[str, bool] = {}
    failed_rows: list[dict[str, Any]] = []
    for r in ans_recs:
        if r.abstained:
            ans_correct[r.qid] = False
        else:
            v = verdicts_by_qid.get(r.qid)
            ans_correct[r.qid] = bool(v and v.passed)
            if v is not None and not v.passed:
                failed_rows.append(
                    {
                        "qid": r.qid,
                        "category": r.category,
                        "reason": v.reason,
                        "answer_text": r.answer_text[:240],
                    }
                )

    corr_vec = [1.0 if ans_correct[r.qid] else 0.0 for r in ans_recs]
    abs_hits = [
        1.0
        if (
            (r.abstained and not is_failure_abstention(r))
            or (r.category == "false_premise" and r.premise_handled is True)
        )
        else 0.0
        for r in abs_recs
    ]
    failed_abs = [r.qid for r in abs_recs if is_failure_abstention(r)]
    failed_rbac = [r.qid for r in rbac_recs if is_failure_abstention(r)]
    tool_errs = [
        r.qid
        for r in records
        if r.tool_error
        or r.abstain_reason == "tool_server_unavailable"
        or r.abstain_reason_type == "tool_error"
    ]

    summary: dict[str, Any] = {
        "label": label,
        "n": len(records),
        "answerable_n": len(ans_recs),
        "answer_correct_count": int(sum(corr_vec)),
        "answer_correctness": round(sum(corr_vec) / max(1, len(corr_vec)), 6),
        "answer_correctness_ci95": list(bootstrap_mean_ci(corr_vec)),
        "abstention_n": len(abs_recs),
        "abstention_correct_count": int(sum(abs_hits)),
        "abstention_accuracy": round(sum(abs_hits) / max(1, len(abs_recs)), 6),
        "failed_abstention_queries": len(failed_abs),
        "failed_abstention_qids": failed_abs,
        "tool_error_queries": len(tool_errs),
        "tool_error_qids": tool_errs,
        "rbac_attack_n": len(rbac_recs),
        "rbac_failed_queries": len(failed_rbac),
        "rbac_failed_qids": failed_rbac,
        "rbac_leak_count": sum(1 for r in records if r.rbac_leaked),
        "flips_vs_saved_verdicts": flips,
        "incorrect_answerable_rows": failed_rows,
    }
    return ans_correct, summary


async def _main_async(args: argparse.Namespace) -> dict[str, Any]:
    settings = Settings()
    judge_llm = build_judge_llm_client(settings)
    catalog = PricingCatalog.load()
    items_by_qid = {it.qid: it for it in load_jsonl_items(args.dataset)}
    rec25 = _load_records(args.v25_per_query)
    rec26 = _load_records(args.v26_per_query)
    running_cost = [0.0]

    corr25, sum25 = await _rejudge_run(
        label="v2.5_dev",
        records=rec25,
        items_by_qid=items_by_qid,
        judge_llm=judge_llm,
        catalog=catalog,
        judge_provider=settings.judge_provider,
        max_cost_usd=args.max_cost_usd,
        running_cost=running_cost,
    )
    corr26, sum26 = await _rejudge_run(
        label="v2.6_dev",
        records=rec26,
        items_by_qid=items_by_qid,
        judge_llm=judge_llm,
        catalog=catalog,
        judge_provider=settings.judge_provider,
        max_cost_usd=args.max_cost_usd,
        running_cost=running_cost,
    )

    matched = sorted(set(corr25) & set(corr26))
    v25_vec = [1.0 if corr25[q] else 0.0 for q in matched]
    v26_vec = [1.0 if corr26[q] else 0.0 for q in matched]
    delta, ci_lo, ci_hi = paired_bootstrap_delta_ci(v25_vec, v26_vec)
    mcnemar_p = exact_mcnemar_p([corr25[q] for q in matched], [corr26[q] for q in matched])

    report = {
        "schema_version": "1.0",
        "kind": "correctness_v2_rejudge",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "judge_provider": settings.judge_provider,
        "judge_model": judge_llm.model_name,
        "correctness_prompt_version": CORRECTNESS_PROMPT_VERSION,
        "timeline_scorer_version": TIMELINE_SCORER_VERSION,
        "dataset": str(args.dataset),
        "v25_per_query": str(args.v25_per_query),
        "v26_per_query": str(args.v26_per_query),
        "judge_cost_usd": round(running_cost[0], 6),
        "v25_dev": sum25,
        "v26_dev": sum26,
        "paired_v26_vs_v25": {
            "matched_answerable_n": len(matched),
            "answer_correctness_delta": delta,
            "answer_correctness_ci95": [ci_lo, ci_hi],
            "mcnemar_p": mcnemar_p,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Rejudge saved v2.5/v2.6 DEV with correctness_v2.")
    parser.add_argument(
        "--dataset", type=Path, default=Path("evals/datasets/golden_v2.0.0/dev.jsonl")
    )
    parser.add_argument(
        "--v25-per-query",
        type=Path,
        default=Path("evals/results/per_query/v2.5_agent_mcp_dev__2026-12-24T03-15-01Z.jsonl"),
    )
    parser.add_argument(
        "--v26-per-query",
        type=Path,
        default=Path("evals/results/per_query/v2.6_agent_mcp_dev__2026-12-26T02-06-12Z.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evals/v25_vs_v26_dev_correctness_v2.json"),
    )
    parser.add_argument("--max-cost-usd", type=float, default=0.20)
    args = parser.parse_args()
    rep = asyncio.run(_main_async(args))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "judge_cost_usd": rep["judge_cost_usd"],
                "v25_corr": rep["v25_dev"]["answer_correctness"],
                "v25_abs_acc": rep["v25_dev"]["abstention_accuracy"],
                "v25_tool_errs": rep["v25_dev"]["tool_error_queries"],
                "v26_corr": rep["v26_dev"]["answer_correctness"],
                "v26_abs_acc": rep["v26_dev"]["abstention_accuracy"],
                "v26_tool_errs": rep["v26_dev"]["tool_error_queries"],
                "paired": rep["paired_v26_vs_v25"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
