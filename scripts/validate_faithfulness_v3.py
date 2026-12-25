"""Validate faithfulness_v3 judge against the 50-row blind human consensus set."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import uuid
from pathlib import Path
from typing import Any

from evals.judges.faithfulness import FAITHFULNESS_PROMPT_VERSION, judge_faithfulness
from evals.stats import exact_mcnemar_p, paired_bootstrap_delta_ci, wilson_ci

from gdelt_intel.config import Settings
from gdelt_intel.llm import PricingCatalog, build_llm_client
from gdelt_intel.retrieval.dense import RetrievedChunk

_CHUNK_HEADER_RE = re.compile(r"^\[([0-9a-fA-F-]{36})\]\s*(.*)$")


def _parse_context_chunks(context_text: str) -> list[RetrievedChunk]:
    """Reconstruct RetrievedChunk list from serialized human-review context blocks."""
    chunks: list[RetrievedChunk] = []
    for idx, block in enumerate(context_text.split("\n\n---\n\n")):
        raw = block.strip()
        if not raw:
            continue
        lines = raw.splitlines()
        first = lines[0].strip()
        m = _CHUNK_HEADER_RE.match(first)
        if m:
            cid = uuid.UUID(m.group(1))
            title = m.group(2).strip()
            body = "\n".join(lines[1:]).strip()
        else:
            cid = uuid.uuid5(uuid.NAMESPACE_OID, f"ctx-{idx}")
            title = ""
            body = raw
        chunks.append(
            RetrievedChunk(
                chunk_id=cid,
                doc_id=cid,
                tenant_id="global_public",
                access_role="public",
                source_type="gdelt_event",
                title=title,
                text=body,
            )
        )
    return chunks


def _confusion(rows: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    tp = fn = tn = fp = 0
    for r in rows:
        gold = bool(r["gold_faithful"])
        pred = bool(r[pred_key])
        if gold and pred:
            tp += 1
        elif gold and not pred:
            fn += 1
        elif not gold and not pred:
            tn += 1
        else:
            fp += 1
    n = len(rows)
    gold_true = tp + fn
    gold_false = tn + fp
    agree = tp + tn
    tpr = round(tp / gold_true, 4) if gold_true else 0.0
    tnr = round(tn / gold_false, 4) if gold_false else 0.0
    agr = round(agree / n, 4) if n else 0.0
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "gold_true": gold_true,
        "gold_false": gold_false,
        "agree": agree,
        "disagree": n - agree,
        "agreement_rate": agr,
        "agreement_ci95": list(wilson_ci(agree, max(1, n))),
        "tpr": tpr,
        "tpr_ci95": list(wilson_ci(tp, max(1, gold_true))),
        "tnr": tnr,
        "tnr_ci95": list(wilson_ci(tn, max(1, gold_false))),
    }


async def _run(
    *,
    human_path: Path,
    pq_path: Path,
    human_rows: list[dict[str, Any]],
    pq_by_qid: dict[str, dict[str, Any]],
) -> dict[str, Any]:

    cfg = Settings()
    judge_model_id = cfg.judge_model or cfg.llm_model
    judge_llm = build_llm_client(cfg, model_override=judge_model_id)
    catalog = PricingCatalog.load()

    sem = asyncio.Semaphore(8)
    total_cost_usd = 0.0

    async def _eval_row(row: dict[str, Any]) -> dict[str, Any]:
        nonlocal total_cost_usd
        qid = str(row["qid"])
        pq = pq_by_qid[qid]
        v2_pred = bool(pq["faithfulness"]["passed"])
        full_answer = str(pq.get("answer_text") or row["answer_text"])
        chunks = _parse_context_chunks(str(row["context_text"]))
        async with sem:
            out, usage = await judge_faithfulness(
                judge_llm,
                question=str(row["question"]),
                answer=full_answer,
                retrieved_chunks=chunks,
            )
            total_cost_usd += catalog.compute_cost_usd(usage)
        return {
            "label_id": row["label_id"],
            "qid": qid,
            "split_half": row["split_half"],
            "gold_faithful": bool(row["gold_faithful"]),
            "human_reason": str(row.get("reason") or ""),
            "v2_pred": v2_pred,
            "v3_pred": bool(out.supported),
            "v3_reason": out.reason,
            "v3_unsupported_claims": list(out.unsupported_claims),
        }

    scored = list(await asyncio.gather(*(_eval_row(r) for r in human_rows)))

    tune_rows = [r for r in scored if r["split_half"] == "tune"]
    held_rows = [r for r in scored if r["split_half"] == "held_out"]

    v2_correct = [1.0 if r["v2_pred"] == r["gold_faithful"] else 0.0 for r in scored]
    v3_correct = [1.0 if r["v3_pred"] == r["gold_faithful"] else 0.0 for r in scored]
    acc_delta, acc_lo, acc_hi = paired_bootstrap_delta_ci(v2_correct, v3_correct)
    mcnemar_p = exact_mcnemar_p(
        [r["v2_pred"] == r["gold_faithful"] for r in scored],
        [r["v3_pred"] == r["gold_faithful"] for r in scored],
    )

    neg_rows = [r for r in scored if not r["gold_faithful"]]
    v2_tnr_vec = [1.0 if not r["v2_pred"] else 0.0 for r in neg_rows]
    v3_tnr_vec = [1.0 if not r["v3_pred"] else 0.0 for r in neg_rows]
    tnr_delta, tnr_lo, tnr_hi = paired_bootstrap_delta_ci(v2_tnr_vec, v3_tnr_vec)

    pos_rows = [r for r in scored if r["gold_faithful"]]
    v2_tpr_vec = [1.0 if r["v2_pred"] else 0.0 for r in pos_rows]
    v3_tpr_vec = [1.0 if r["v3_pred"] else 0.0 for r in pos_rows]
    tpr_delta, tpr_lo, tpr_hi = paired_bootstrap_delta_ci(v2_tpr_vec, v3_tpr_vec)

    report = {
        "schema_version": "2.0",
        "kind": "judge_validation_human_50",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompt_version": FAITHFULNESS_PROMPT_VERSION,
        "baseline_prompt_version": "faithfulness_v2",
        "human_evidence": True,
        "label_source": "human:kov",
        "judge_model": judge_llm.model_name,
        "cost_usd": round(total_cost_usd, 6),
        "inputs": {
            "human_labels": str(human_path),
            "per_query_dev": str(pq_path),
        },
        "overall": _confusion(scored, "v3_pred"),
        "tune": _confusion(tune_rows, "v3_pred"),
        "held_out": _confusion(held_rows, "v3_pred"),
        "baseline_v2_overall": _confusion(scored, "v2_pred"),
        "paired_v3_vs_v2": {
            "n": len(scored),
            "agreement_delta": acc_delta,
            "agreement_ci95": [acc_lo, acc_hi],
            "agreement_mcnemar_p": mcnemar_p,
            "tpr_delta": tpr_delta,
            "tpr_ci95": [tpr_lo, tpr_hi],
            "tnr_delta": tnr_delta,
            "tnr_ci95": [tnr_lo, tnr_hi],
            "v2_wrong_to_v3_right": [
                r["label_id"]
                for r in scored
                if (r["v2_pred"] != r["gold_faithful"]) and (r["v3_pred"] == r["gold_faithful"])
            ],
            "v2_right_to_v3_wrong": [
                r["label_id"]
                for r in scored
                if (r["v2_pred"] == r["gold_faithful"]) and (r["v3_pred"] != r["gold_faithful"])
            ],
        },
        "error_breakdown": {
            "judge_caught_unfaithful_ids": [
                r["label_id"] for r in scored if (not r["gold_faithful"]) and (not r["v3_pred"])
            ],
            "judge_missed_unfaithful_rows": [
                {
                    "label_id": r["label_id"],
                    "qid": r["qid"],
                    "split_half": r["split_half"],
                    "human_reason": r["human_reason"],
                    "v3_reason": r["v3_reason"],
                }
                for r in scored
                if (not r["gold_faithful"]) and r["v3_pred"]
            ],
            "judge_false_alarm_rows": [
                {
                    "label_id": r["label_id"],
                    "qid": r["qid"],
                    "split_half": r["split_half"],
                    "v3_reason": r["v3_reason"],
                }
                for r in scored
                if r["gold_faithful"] and (not r["v3_pred"])
            ],
        },
        "caveat": (
            "Covers the 50-row stratified calibration subset (n=6 human-unfaithful rows, wide "
            "TNR CI); calibration disabled abstention (DEV-008); separate-rater kappa remains null."
        ),
    }
    return report


def main() -> int:
    human_path = Path("evals/labels/faithfulness_v2_human_50.jsonl")
    pq_path = Path(
        "evals/results/judge_calibration/"
        "v0.2c_tuned_rag_no_abstain_dev__2026-12-22T10-57-06Z.per_query.jsonl"
    )
    out_path = Path("reports/judge_validation/faithfulness_v3_human_50.json")
    human_rows = [
        json.loads(line)
        for line in human_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pq_by_qid = {
        row["qid"]: row
        for row in (
            json.loads(line)
            for line in pq_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    rep = asyncio.run(
        _run(
            human_path=human_path,
            pq_path=pq_path,
            human_rows=human_rows,
            pq_by_qid=pq_by_qid,
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "prompt_version": rep["prompt_version"],
                "cost_usd": rep["cost_usd"],
                "v2_overall": {
                    k: rep["baseline_v2_overall"][k]
                    for k in ("agreement_rate", "tpr", "tnr", "tp", "fn", "tn", "fp")
                },
                "v3_overall": {
                    k: rep["overall"][k]
                    for k in ("agreement_rate", "tpr", "tnr", "tp", "fn", "tn", "fp")
                },
                "v3_held_out": {
                    k: rep["held_out"][k]
                    for k in ("agreement_rate", "tpr", "tnr", "tp", "fn", "tn", "fp")
                },
                "paired_v3_vs_v2": rep["paired_v3_vs_v2"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
