"""Retrospective check of faithfulness_v3 on the 50-row AI-assisted answer key (known errors).

IMPORTANT: `faithfulness_v3` prompt rules were written after inspecting the 6 unfaithful
rows in `evals/labels/faithfulness_v2_human_50.jsonl` (`label_source: "ai:kov"`,
`human_evidence: false`). This script verifies whether the updated judge catches those
known errors without breaking the 44 faithful rows; it is NOT a held-out evaluation,
NOT human evidence, and MUST NOT be cited as proof of improved out-of-sample TNR.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import uuid
from pathlib import Path
from typing import Any

from evals.judges.faithfulness import FAITHFULNESS_PROMPT_VERSION, judge_faithfulness

from gdelt_intel.config import Settings
from gdelt_intel.llm import PricingCatalog, build_llm_client
from gdelt_intel.retrieval.dense import RetrievedChunk

_CHUNK_HEADER_RE = re.compile(r"^\[([0-9a-fA-F-]{36})\]\s*(.*)$")


def _parse_context_chunks(context_text: str) -> list[RetrievedChunk]:
    """Reconstruct RetrievedChunk list from serialized context blocks."""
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


def _counts(rows: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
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
    return {
        "n": n,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "key_faithful_n": gold_true,
        "key_unfaithful_n": gold_false,
        "agree": agree,
        "disagree": n - agree,
        "agreement_rate": round(agree / n, 4) if n else 0.0,
        "known_unfaithful_caught": tn,
        "known_unfaithful_total": gold_false,
        "faithful_passed": tp,
        "faithful_total": gold_true,
    }


async def _run(
    *,
    key_path: Path,
    pq_path: Path,
    key_rows: list[dict[str, Any]],
    pq_by_qid: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    for row in key_rows:
        src = str(row.get("label_source", "")).strip()
        if not src.startswith("ai:"):
            raise ValueError(
                f"{row.get('label_id')}: expected AI-assisted answer key label_source='ai:...', "
                f"got {src!r}"
            )
        if row.get("human_evidence") is not False:
            raise ValueError(
                f"{row.get('label_id')}: expected human_evidence=false on AI-assisted answer key"
            )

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
            "gold_faithful": bool(row["gold_faithful"]),
            "key_reason": str(row.get("reason") or ""),
            "v2_pred": v2_pred,
            "v3_pred": bool(out.supported),
            "v3_reason": out.reason,
            "v3_unsupported_claims": list(out.unsupported_claims),
        }

    scored = list(await asyncio.gather(*(_eval_row(r) for r in key_rows)))
    sources = sorted({str(r.get("label_source", "")) for r in key_rows})

    report = {
        "schema_version": "2.0",
        "kind": "judge_known_error_check_50",
        "evaluation_type": "retrospective_check_on_known_errors",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompt_version": FAITHFULNESS_PROMPT_VERSION,
        "baseline_prompt_version": "faithfulness_v2",
        "human_evidence": False,
        "label_source": sources[0] if len(sources) == 1 else ",".join(sources),
        "judge_model": judge_llm.model_name,
        "cost_usd": round(total_cost_usd, 6),
        "inputs": {
            "reference_labels": str(key_path),
            "per_query_dev": str(pq_path),
        },
        "known_errors_check": _counts(scored, "v3_pred"),
        "baseline_v2_counts": _counts(scored, "v2_pred"),
        "row_changes_vs_v2": {
            "v2_mismatch_to_v3_match": [
                r["label_id"]
                for r in scored
                if (r["v2_pred"] != r["gold_faithful"]) and (r["v3_pred"] == r["gold_faithful"])
            ],
            "v2_match_to_v3_mismatch": [
                r["label_id"]
                for r in scored
                if (r["v2_pred"] == r["gold_faithful"]) and (r["v3_pred"] != r["gold_faithful"])
            ],
        },
        "error_breakdown": {
            "caught_known_unfaithful_ids": [
                r["label_id"] for r in scored if (not r["gold_faithful"]) and (not r["v3_pred"])
            ],
            "missed_known_unfaithful_rows": [
                {
                    "label_id": r["label_id"],
                    "qid": r["qid"],
                    "key_reason": r["key_reason"],
                    "v3_reason": r["v3_reason"],
                }
                for r in scored
                if (not r["gold_faithful"]) and r["v3_pred"]
            ],
            "false_alarm_rows": [
                {
                    "label_id": r["label_id"],
                    "qid": r["qid"],
                    "v3_reason": r["v3_reason"],
                }
                for r in scored
                if r["gold_faithful"] and (not r["v3_pred"])
            ],
        },
        "caveat": (
            "Retrospective check on known errors only: faithfulness_v3 rules were written after "
            "inspecting the 6 unfaithful rows in evals/labels/faithfulness_v2_human_50.jsonl "
            "(an AI-assisted answer key with label_source='ai:kov', human_evidence=false; not "
            "a blind 3-reviewer human consensus and not human evidence). Do not treat these "
            "counts as held-out evaluation or proof of improved out-of-sample TNR; a fresh "
            "independent human-labelled set is required to validate faithfulness_v3."
        ),
    }
    return report


def main() -> int:
    key_path = Path("evals/labels/faithfulness_v2_human_50.jsonl")
    pq_path = Path(
        "evals/results/judge_calibration/"
        "v0.2c_tuned_rag_no_abstain_dev__2026-12-22T10-57-06Z.per_query.jsonl"
    )
    out_path = Path("reports/judge_validation/faithfulness_v3_known_errors_50.json")
    key_rows = [
        json.loads(line)
        for line in key_path.read_text(encoding="utf-8").splitlines()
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
            key_path=key_path,
            pq_path=pq_path,
            key_rows=key_rows,
            pq_by_qid=pq_by_qid,
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "prompt_version": rep["prompt_version"],
                "evaluation_type": rep["evaluation_type"],
                "human_evidence": rep["human_evidence"],
                "label_source": rep["label_source"],
                "cost_usd": rep["cost_usd"],
                "baseline_v2_counts": rep["baseline_v2_counts"],
                "known_errors_check": rep["known_errors_check"],
                "row_changes_vs_v2": rep["row_changes_vs_v2"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
