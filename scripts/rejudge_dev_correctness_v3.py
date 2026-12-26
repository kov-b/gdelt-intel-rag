#!/usr/bin/env python3
"""Rejudge saved v2.5/v2.6 DEV answers and all 5 smoke runs with `correctness_v3`.

Records EVERY verdict flip in BOTH directions (false->true and true->false) compared to the
prior `correctness_v2` verdict (or saved `correctness` field), with exact old/new reasons.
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
from evals.schemas import (  # noqa: E402
    ANSWERABLE_CATEGORIES,
    GoldenItem,
    JudgeVerdictRecord,
    PerQueryRecord,
)
from evals.stats import bootstrap_mean_ci  # noqa: E402

from gdelt_intel.config import Settings  # noqa: E402
from gdelt_intel.llm import PricingCatalog, build_judge_llm_client  # noqa: E402


def _load_records(path: Path) -> list[PerQueryRecord]:
    return [
        PerQueryRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_v2_baseline_map(v2_report_path: Path, key: str) -> dict[str, tuple[bool | None, str]]:
    """Build per-qid old verdict overrides from the saved `correctness_v2` rejudge report."""
    if not v2_report_path.is_file():
        return {}
    data = json.loads(v2_report_path.read_text(encoding="utf-8"))
    section = data.get(key) or {}
    out: dict[str, tuple[bool | None, str]] = {}
    for fl in section.get("flips_vs_saved_verdicts") or []:
        out[str(fl["qid"])] = (bool(fl["new_passed"]), str(fl.get("new_reason") or ""))
    return out


async def _rejudge_one_run(
    *,
    label: str,
    per_query_path: Path,
    items_by_qid: dict[str, GoldenItem],
    judge_llm: Any,
    catalog: PricingCatalog,
    judge_provider: str,
    max_cost_usd: float,
    running_cost: list[float],
    old_overrides: dict[str, tuple[bool | None, str]] | None = None,
) -> dict[str, Any]:
    records = _load_records(per_query_path)
    sem = asyncio.Semaphore(8)
    lock = asyncio.Lock()
    verdicts_by_qid: dict[str, JudgeVerdictRecord] = {}
    flips: list[dict[str, Any]] = []
    overrides = old_overrides or {}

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
            if rec.qid in overrides:
                old_passed, old_reason = overrides[rec.qid]
            else:
                old_passed = bool(rec.correctness.passed) if rec.correctness is not None else None
                old_reason = rec.correctness.reason if rec.correctness is not None else ""
            if old_passed is not None and old_passed != new_v.passed:
                direction = (
                    "false_to_true" if (not old_passed and new_v.passed) else "true_to_false"
                )
                flips.append(
                    {
                        "run": label,
                        "qid": rec.qid,
                        "category": rec.category,
                        "direction": direction,
                        "old_passed": old_passed,
                        "old_reason": old_reason,
                        "new_passed": new_v.passed,
                        "new_reason": new_v.reason,
                        "answer_text": rec.answer_text,
                    }
                )

    await asyncio.gather(*(_score(r) for r in records))

    ans_recs = [r for r in records if r.category in ANSWERABLE_CATEGORIES]
    old_corr_vec: list[float] = []
    new_corr_vec: list[float] = []
    for r in ans_recs:
        if r.abstained:
            old_corr_vec.append(0.0)
            new_corr_vec.append(0.0)
            continue
        if r.qid in overrides:
            old_p = bool(overrides[r.qid][0])
        elif r.category == "timeline" and r.qid in verdicts_by_qid:
            old_p = verdicts_by_qid[r.qid].passed
        else:
            old_p = bool(r.correctness.passed) if r.correctness is not None else False
        old_corr_vec.append(1.0 if old_p else 0.0)
        v = verdicts_by_qid.get(r.qid)
        new_corr_vec.append(1.0 if (v and v.passed) else 0.0)

    flips.sort(key=lambda f: (f["direction"], f["qid"]))
    return {
        "label": label,
        "per_query_file": str(per_query_path),
        "n": len(records),
        "answerable_n": len(ans_recs),
        "old_correct_count": int(sum(old_corr_vec)),
        "old_answer_correctness": round(sum(old_corr_vec) / max(1, len(old_corr_vec)), 6),
        "new_correct_count": int(sum(new_corr_vec)),
        "new_answer_correctness": round(sum(new_corr_vec) / max(1, len(new_corr_vec)), 6),
        "new_answer_correctness_ci95": list(bootstrap_mean_ci(new_corr_vec)),
        "flip_count": len(flips),
        "false_to_true_count": sum(1 for f in flips if f["direction"] == "false_to_true"),
        "true_to_false_count": sum(1 for f in flips if f["direction"] == "true_to_false"),
        "flips": flips,
    }


async def _main_async(args: argparse.Namespace) -> dict[str, Any]:
    settings = Settings()
    judge_llm = build_judge_llm_client(settings)
    catalog = PricingCatalog.load()
    items_by_qid = {it.qid: it for it in load_jsonl_items(args.dataset)}
    running_cost = [0.0]

    v25_ov = _load_v2_baseline_map(args.v2_report, "v25_dev")
    v26_ov = _load_v2_baseline_map(args.v2_report, "v26_dev")

    targets: list[tuple[str, Path, dict[str, tuple[bool | None, str]]]] = [
        ("v2.5_dev", args.v25_per_query, v25_ov),
        ("v2.6_dev", args.v26_per_query, v26_ov),
        *args.smoke_targets,
    ]

    results: list[dict[str, Any]] = []
    all_flips: list[dict[str, Any]] = []
    for label, pq_path, overrides in targets:
        res = await _rejudge_one_run(
            label=label,
            per_query_path=pq_path,
            items_by_qid=items_by_qid,
            judge_llm=judge_llm,
            catalog=catalog,
            judge_provider=settings.judge_provider,
            max_cost_usd=args.max_cost_usd,
            running_cost=running_cost,
            old_overrides=overrides,
        )
        results.append(res)
        all_flips.extend(res["flips"])

    report = {
        "schema_version": "1.0",
        "kind": "correctness_v3_rejudge",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "judge_provider": settings.judge_provider,
        "judge_model": judge_llm.model_name,
        "correctness_prompt_version": CORRECTNESS_PROMPT_VERSION,
        "timeline_scorer_version": TIMELINE_SCORER_VERSION,
        "dataset": str(args.dataset),
        "judge_cost_usd": round(running_cost[0], 6),
        "total_flips": len(all_flips),
        "false_to_true_total": sum(1 for f in all_flips if f["direction"] == "false_to_true"),
        "true_to_false_total": sum(1 for f in all_flips if f["direction"] == "true_to_false"),
        "runs": results,
        "all_flips": all_flips,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rejudge saved v2.5/v2.6 DEV and 5 smoke files with correctness_v3."
    )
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
        "--v2-report",
        type=Path,
        default=Path("reports/evals/v25_vs_v26_dev_correctness_v2.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evals/correctness_v3_rejudge_dev_and_smoke.json"),
    )
    parser.add_argument("--max-cost-usd", type=float, default=0.30)
    args = parser.parse_args()
    smoke_pq_dir = Path("evals/results/smoke/per_query")
    args.smoke_targets = [
        (p.stem, p, {})
        for p in sorted(smoke_pq_dir.glob("*.jsonl"))
        if not p.name.startswith("v2.5_smoke")
    ]
    rep = asyncio.run(_main_async(args))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "judge_cost_usd": rep["judge_cost_usd"],
                "total_flips": rep["total_flips"],
                "false_to_true_total": rep["false_to_true_total"],
                "true_to_false_total": rep["true_to_false_total"],
                "runs": [
                    {
                        "label": r["label"],
                        "old": r["old_answer_correctness"],
                        "new": r["new_answer_correctness"],
                        "flips": r["flip_count"],
                    }
                    for r in rep["runs"]
                ],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
