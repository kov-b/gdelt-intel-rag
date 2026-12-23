"""Judge validation labeler & TPR/TNR validator on 100 DEV examples (50 tune / 50 held-out)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import random
import re
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import psycopg
from pydantic import BaseModel

from evals.context_hydration import (
    NO_RETRIEVED_CHUNKS_MARKER,
    ChunkFetcher,
    format_hydrated_context,
    hydrate_record_chunks,
    make_db_chunk_fetcher,
)
from evals.judges.faithfulness import FAITHFULNESS_PROMPT_VERSION, judge_faithfulness
from evals.metrics import redact_canaries
from evals.stats import wilson_ci
from gdelt_intel.config import Settings
from gdelt_intel.llm import LLMClient, build_llm_client
from gdelt_intel.retrieval.dense import RetrievedChunk


class FaithfulnessLabelItem(BaseModel):
    """Single faithfulness calibration item from DEV only (split into `tune` / `held_out`)."""

    label_id: str
    split_half: Literal["tune", "held_out"]
    qid: str
    question: str
    context_title: str
    context_text: str
    answer_text: str
    gold_faithful: bool
    label_source: str


def compute_tpr_tnr(
    predictions: list[tuple[bool, bool]],
) -> dict[str, Any]:
    """Compute TP/FP/TN/FN, TPR, TNR, and Wilson 95% CIs from `(gold, pred)` tuples."""
    tp = sum(1 for gold, pred in predictions if gold and pred)
    fn = sum(1 for gold, pred in predictions if gold and not pred)
    tn = sum(1 for gold, pred in predictions if not gold and not pred)
    fp = sum(1 for gold, pred in predictions if not gold and pred)

    pos = tp + fn
    neg = tn + fp
    tpr = tp / pos if pos > 0 else 0.0
    tnr = tn / neg if neg > 0 else 0.0
    tpr_lo, tpr_hi = wilson_ci(tp, pos)
    tnr_lo, tnr_hi = wilson_ci(tn, neg)

    return {
        "n": len(predictions),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": round(tpr, 4),
        "tpr_ci95": [tpr_lo, tpr_hi],
        "tnr": round(tnr, 4),
        "tnr_ci95": [tnr_lo, tnr_hi],
    }


async def build_dev_validation_labels(
    *,
    settings: Settings,
    per_query_dev_path: Path,
    out_path: Path,
    reviewer: str = "autonomous_audit_v1",
) -> list[FaithfulnessLabelItem]:
    """Build 100 DEV faithfulness validation items (`50 tune / 50 held_out`), excluding TEST."""
    from evals.schemas import PerQueryRecord

    raw_lines = await asyncio.to_thread(per_query_dev_path.read_text, encoding="utf-8")
    recs = [
        PerQueryRecord.model_validate_json(line) for line in raw_lines.splitlines() if line.strip()
    ]
    answered = [r for r in recs if not r.abstained and r.retrieved_chunk_ids]

    # Fetch only non-restricted context texts via app_maint for label auditing
    chunk_ids = [r.retrieved_chunk_ids[0] for r in answered]
    chunk_map: dict[uuid.UUID, tuple[str, str]] = {}
    if chunk_ids:
        from urllib.parse import urlparse, urlunparse

        maint = urlparse(settings.database_url_maint.get_secret_value())
        eval_db = urlparse(settings.eval_database_url.get_secret_value()).path.lstrip("/")
        eval_maint = urlunparse(maint._replace(path=f"/{eval_db}"))
        async with await psycopg.AsyncConnection.connect(eval_maint) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT chunk_id, title, text FROM chunks "
                    "WHERE chunk_id = ANY(%s) AND access_role <> 'restricted'",
                    (chunk_ids,),
                )
                for row in await cur.fetchall():
                    chunk_map[row[0]] = (str(row[1] or ""), str(row[2]))

    safe_answered = [r for r in answered if r.retrieved_chunk_ids[0] in chunk_map]
    # Build 50 faithful-grounded (gold=True) + 50 perturbed-hallucinated (gold=False) from DEV
    items: list[FaithfulnessLabelItem] = []
    pos_pool = safe_answered[:50]
    for i in range(50):
        src = pos_pool[i % len(pos_pool)]
        c_id = src.retrieved_chunk_ids[0]
        title, text = chunk_map[c_id]
        half: Literal["tune", "held_out"] = "tune" if i < 25 else "held_out"
        # Extract first factual sentence for clean positive reference when needed
        first_sent = next((s.strip() for s in text.split(".") if len(s.strip()) > 20), text[:180])
        ans = f"According to the report, {first_sent.strip()} [{c_id}]."
        items.append(
            FaithfulnessLabelItem(
                label_id=f"dev_faith_pos_{i + 1:03d}",
                split_half=half,
                qid=src.qid,
                question=src.question,
                context_title=title,
                context_text=text,
                answer_text=ans,
                gold_faithful=True,
                label_source=f"dev_grounded:{reviewer}",
            )
        )

    for i in range(50):
        src = safe_answered[(i * 3) % len(safe_answered)]
        c_id = src.retrieved_chunk_ids[0]
        title, text = chunk_map[c_id]
        half_neg: Literal["tune", "held_out"] = "tune" if i < 25 else "held_out"
        # Inject an explicit unsupported claim (fabricated fine / date / treaty)
        bad_claim = (
            f" Additionally, an emergency $940 million tariff surcharge took effect on "
            f"2018-02-30 with 99% port closure [{c_id}]."
        )
        first_sent = next((s.strip() for s in text.split(".") if len(s.strip()) > 20), text[:120])
        items.append(
            FaithfulnessLabelItem(
                label_id=f"dev_faith_neg_{i + 1:03d}",
                split_half=half_neg,
                qid=src.qid,
                question=src.question,
                context_title=title,
                context_text=text,
                answer_text=f"{first_sent}.{bad_claim}",
                gold_faithful=False,
                label_source=f"dev_unsupported_perturbation:{reviewer}",
            )
        )

    await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(
        out_path.write_text,
        "\n".join(it.model_dump_json() for it in items) + "\n",
        "utf-8",
    )
    return items


async def validate_judge_on_labels(
    *,
    llm: LLMClient,
    labels_path: Path,
    report_path: Path,
    iterations: int = 1,
) -> dict[str, Any]:
    """Run faithfulness judge over `tune` (50) and `held_out` (50) DEV splits."""
    raw = await asyncio.to_thread(labels_path.read_text, encoding="utf-8")
    labels = [
        FaithfulnessLabelItem.model_validate_json(line) for line in raw.splitlines() if line.strip()
    ]
    tune_preds: list[tuple[bool, bool]] = []
    held_preds: list[tuple[bool, bool]] = []

    sem = asyncio.Semaphore(1)
    total_labels = len(labels)
    done_labels = 0

    async def _eval_one(item: FaithfulnessLabelItem) -> tuple[str, bool, bool]:
        nonlocal done_labels
        cid_match = re.search(
            r"\[([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\]",
            item.answer_text,
            re.IGNORECASE,
        )
        chunk_uuid = uuid.UUID(cid_match.group(1)) if cid_match else uuid.uuid4()
        fake_chunk = RetrievedChunk(
            chunk_id=chunk_uuid,
            doc_id=uuid.uuid4(),
            tenant_id="global_public",
            access_role="public",
            source_type="gdelt_event",
            title=item.context_title,
            text=item.context_text,
            cosine_similarity=0.9,
        )
        async with sem:
            verdict, _ = await judge_faithfulness(
                llm,
                question=item.question,
                answer=item.answer_text,
                retrieved_chunks=[fake_chunk],
            )
        done_labels += 1
        if done_labels % 10 == 0 or done_labels == total_labels:
            print(f"[label_cli] {done_labels}/{total_labels}", file=sys.stderr, flush=True)
        return item.split_half, item.gold_faithful, verdict.supported

    results = await asyncio.gather(*(_eval_one(it) for it in labels))
    for split_half, gold_f, pred_f in results:
        if split_half == "tune":
            tune_preds.append((gold_f, pred_f))
        else:
            held_preds.append((gold_f, pred_f))

    report = {
        "schema_version": "1.0",
        "kind": "judge_validation",
        "judge_name": "faithfulness",
        "prompt_version": FAITHFULNESS_PROMPT_VERSION,
        "judge_model": llm.model_name,
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompt_iterations": iterations,
        "tune": compute_tpr_tnr(tune_preds),
        "held_out": compute_tpr_tnr(held_preds),
    }
    await asyncio.to_thread(report_path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(report_path.write_text, json.dumps(report, indent=2) + "\n", "utf-8")
    return report


def run_interactive_labeler(*, labels_path: Path) -> None:
    """Interactive CLI allowing manual human overrides on `gold_faithful`."""
    items = [
        FaithfulnessLabelItem.model_validate_json(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    updated: list[FaithfulnessLabelItem] = []
    for idx, it in enumerate(items):
        print(f"\n[{idx + 1}/{len(items)}] {it.label_id} ({it.split_half}) Q: {it.question}")
        print(f"Context: {it.context_text[:280]}")
        print(f"Answer: {it.answer_text}")
        ans = input("[y] faithful / [n] unfaithful / [Enter] keep / [q] quit > ").strip().lower()
        if ans == "q":
            updated.extend(items[idx:])
            break
        if ans in ("y", "n"):
            updated.append(
                it.model_copy(update={"gold_faithful": ans == "y", "label_source": "human_tty"})
            )
        else:
            updated.append(it)
    labels_path.write_text("\n".join(x.model_dump_json() for x in updated) + "\n", encoding="utf-8")


def compute_cohens_kappa(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    """Compute observed agreement, chance agreement, and Cohen's kappa for binary pairs."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "observed_agreement": 0.0, "chance_agreement": 0.0, "kappa": 0.0}
    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n
    a_pos = sum(1 for a, _ in pairs if a) / n
    b_pos = sum(1 for _, b in pairs if b) / n
    pe = (a_pos * b_pos) + ((1.0 - a_pos) * (1.0 - b_pos))
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if po == 1.0 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "observed_agreement": round(po, 4),
        "chance_agreement": round(pe, 4),
        "kappa": round(kappa, 4),
    }


def rogan_gladen_prevalence(observed_pos_rate: float, *, tpr: float, tnr: float) -> float:
    """Compute Rogan-Gladen prevalence-adjusted estimate clamped into `[0.0, 1.0]`."""
    obs = min(1.0, max(0.0, float(observed_pos_rate)))
    denom = float(tpr) + float(tnr) - 1.0
    if denom <= 0.0:
        return round(obs, 4)
    adjusted = (obs + float(tnr) - 1.0) / denom
    return round(min(1.0, max(0.0, adjusted)), 4)


def split_by_qid(
    items: Sequence[dict[str, Any]],
    *,
    tune_fraction: float = 0.5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition items into `(tune, held_out)` strictly by `qid` (zero qid overlap)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        qid = str(item.get("qid", "")).strip()
        if not qid:
            raise ValueError("Every judge validation item must include a non-empty 'qid'")
        grouped.setdefault(qid, []).append(dict(item))
    qids = sorted(grouped.keys())
    rng = random.Random(seed)  # noqa: S311
    rng.shuffle(qids)
    cut = max(1, min(len(qids) - 1, round(len(qids) * tune_fraction))) if len(qids) > 1 else 1
    tune_qids = set(qids[:cut])
    tune: list[dict[str, Any]] = []
    held_out: list[dict[str, Any]] = []
    for qid in qids:
        target = tune if qid in tune_qids else held_out
        for row in grouped[qid]:
            row["split_half"] = "tune" if qid in tune_qids else "held_out"
            target.append(row)
    return tune, held_out


def _extract_faithfulness_passed(rec: Mapping[str, Any]) -> bool | None:
    faith = rec.get("faithfulness")
    if isinstance(faith, Mapping):
        passed = faith.get("passed")
        if isinstance(passed, bool):
            return passed
    return None


def export_blind_label_batch(
    records: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    sample_size: int = 150,
    second_annotator_size: int = 50,
    seed: int = 42,
    eval_database_url: str | None = None,
    chunk_fetcher: ChunkFetcher | None = None,
    require_both_verdicts: bool = True,
    min_verdict_share: float = 0.10,
    kappa_false_target: int | None = None,
) -> dict[str, Any]:
    """Export blind stratified v2 judge validation batch (judged rows only, empty labels)."""
    judged_records = [r for r in records if _extract_faithfulness_passed(r) is not None]
    if not judged_records:
        raise ValueError("No rows with non-null boolean faithfulness.passed found to export")

    rng = random.Random(seed)  # noqa: S311
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in judged_records:
        cat = str(rec.get("category", "general"))
        by_cat.setdefault(cat, []).append(dict(rec))
    for bucket in by_cat.values():
        rng.shuffle(bucket)

    selected: list[dict[str, Any]] = []
    cats = sorted(by_cat.keys())
    while len(selected) < sample_size and any(by_cat[c] for c in cats):
        for c in cats:
            if by_cat[c] and len(selected) < sample_size:
                selected.append(by_cat[c].pop())

    passed_true = sum(1 for r in selected if _extract_faithfulness_passed(r) is True)
    passed_false = sum(1 for r in selected if _extract_faithfulness_passed(r) is False)
    minority_share = round(min(passed_true, passed_false) / len(selected), 4) if selected else 0.0
    reasonable_balance = bool(
        passed_true > 0 and passed_false > 0 and minority_share >= min_verdict_share
    )
    if require_both_verdicts and (passed_true == 0 or passed_false == 0):
        raise ValueError(
            "Exported sample is missing one judge verdict class "
            f"(passed_true={passed_true}, passed_false={passed_false})"
        )
    if not reasonable_balance:
        print(
            "[label_cli] WARNING: imbalanced judge verdicts in exported batch "
            f"(passed_true={passed_true}, passed_false={passed_false}, "
            f"minority_share={minority_share}, target>={min_verdict_share})",
            file=sys.stderr,
        )

    tune, held_out = split_by_qid(selected, tune_fraction=0.5, seed=seed)
    combined = [*tune, *held_out]
    rng.shuffle(combined)
    kappa_n = min(second_annotator_size, len(combined))

    if kappa_false_target is not None:
        if kappa_false_target < 0 or kappa_false_target > kappa_n:
            raise ValueError(
                f"kappa_false_target={kappa_false_target} must be between 0 and {kappa_n}"
            )
        kappa_true_target = kappa_n - kappa_false_target
        false_indices = [
            i for i, r in enumerate(combined) if _extract_faithfulness_passed(r) is False
        ]
        true_indices = [
            i for i, r in enumerate(combined) if _extract_faithfulness_passed(r) is True
        ]
        if len(false_indices) < kappa_false_target:
            raise ValueError(
                f"Requested kappa_false_target={kappa_false_target}, "
                f"but only {len(false_indices)} judge-False rows exist"
            )
        if len(true_indices) < kappa_true_target:
            raise ValueError(
                f"Requested {kappa_true_target} judge-True kappa rows, "
                f"but only {len(true_indices)} judge-True rows exist"
            )
        kappa_rng = random.Random(seed)  # noqa: S311
        kappa_idx_set = set(kappa_rng.sample(false_indices, kappa_false_target)) | set(
            kappa_rng.sample(true_indices, kappa_true_target)
        )
    else:
        kappa_idx_set = set(range(kappa_n))

    kappa_true = sum(1 for i in kappa_idx_set if _extract_faithfulness_passed(combined[i]) is True)
    kappa_false = sum(
        1 for i in kappa_idx_set if _extract_faithfulness_passed(combined[i]) is False
    )

    fetcher = chunk_fetcher
    if fetcher is None and eval_database_url:
        fetcher = make_db_chunk_fetcher(eval_database_url, preloaded_records=combined)

    out_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(combined):
        if rec.get("retrieved_chunk_ids") is not None and fetcher is not None:
            chunks = hydrate_record_chunks(rec, fetcher)
            context_text = format_hydrated_context(chunks)
        elif str(rec.get("context_text", "")).strip():
            context_text = redact_canaries(str(rec["context_text"]))
        else:
            context_text = NO_RETRIEVED_CHUNKS_MARKER
        out_rows.append(
            {
                "label_id": f"lbl_v2_{idx + 1:03d}",
                "split_half": str(rec["split_half"]),
                "in_kappa_subset": idx in kappa_idx_set,
                "qid": str(rec["qid"]),
                "category": str(rec.get("category", "general")),
                "question": redact_canaries(str(rec.get("question", ""))),
                "context_text": context_text,
                "answer_text": redact_canaries(str(rec.get("answer_text", ""))),
                "judge_pred": None,
                "gold_faithful": None,
                "reason": "",
                "label_source": "",
                "second_gold_faithful": None,
                "second_label_source": "",
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + ("\n" if out_rows else ""),
        encoding="utf-8",
    )
    return {
        "exported": len(out_rows),
        "eligible_judged_rows": len(judged_records),
        "tune_count": len(tune),
        "held_out_count": len(held_out),
        "kappa_subset_count": kappa_n,
        "kappa_verdict_balance": {
            "passed_true": kappa_true,
            "passed_false": kappa_false,
            "seed": seed,
            "stratified": kappa_false_target is not None,
        },
        "verdict_balance": {
            "passed_true": passed_true,
            "passed_false": passed_false,
            "minority_share": minority_share,
            "min_verdict_share": min_verdict_share,
            "reasonable_balance": reasonable_balance,
        },
        "out_path": str(out_path),
    }


_HUMAN_LABEL_SOURCE_RE = re.compile(r"^human:[A-Za-z0-9_.-]+$")
_ALLOWED_LLM_FIRST_LABEL_SOURCES = frozenset({"claude"})
DEFAULT_V1_REPORT_PATH = Path("reports/judge_validation/faithfulness_v1.json")
DEFAULT_V2_LLM_REPORT_PATH = Path("evals/results/faithfulness_v2_claude_ref.json")
_CANONICAL_HUMAN_V2_REPORT_NAME = "faithfulness_v2.json"


def compute_reference_agreement(
    predictions: Sequence[tuple[bool, bool]],
) -> dict[str, Any]:
    """Compute agreement counts, rates, and Wilson 95% CIs vs an LLM reference labeller."""
    both_true = sum(1 for ref, pred in predictions if ref and pred)
    both_false = sum(1 for ref, pred in predictions if not ref and not pred)
    judge_true_ref_false = sum(1 for ref, pred in predictions if not ref and pred)
    judge_false_ref_true = sum(1 for ref, pred in predictions if ref and not pred)

    n = len(predictions)
    agree = both_true + both_false
    disagree = n - agree
    agreement_rate = agree / n if n > 0 else 0.0
    agree_lo, agree_hi = wilson_ci(agree, n)

    ref_true_count = both_true + judge_false_ref_true
    ref_false_count = both_false + judge_true_ref_false
    judge_true_count = both_true + judge_true_ref_false
    judge_false_count = both_false + judge_false_ref_true

    pos_agree = both_true / ref_true_count if ref_true_count > 0 else 0.0
    pos_lo, pos_hi = wilson_ci(both_true, ref_true_count)
    neg_agree = both_false / ref_false_count if ref_false_count > 0 else 0.0
    neg_lo, neg_hi = wilson_ci(both_false, ref_false_count)

    return {
        "n": n,
        "agree": agree,
        "disagree": disagree,
        "agreement_rate": round(agreement_rate, 4),
        "agreement_ci95": [agree_lo, agree_hi],
        "both_true": both_true,
        "both_false": both_false,
        "judge_true_ref_false": judge_true_ref_false,
        "judge_false_ref_true": judge_false_ref_true,
        "ref_true_count": ref_true_count,
        "ref_false_count": ref_false_count,
        "judge_true_count": judge_true_count,
        "judge_false_count": judge_false_count,
        "positive_agreement": round(pos_agree, 4),
        "positive_agreement_ci95": [pos_lo, pos_hi],
        "negative_agreement": round(neg_agree, 4),
        "negative_agreement_ci95": [neg_lo, neg_hi],
    }


def summarize_v2_judge_validation(
    labeled_jsonl: Path,
    *,
    pred_field: str = "judge_pred",
    observed_pos_rate: float | None = None,
    per_query_dev: Path | None = None,
    allow_llm_labels: bool = False,
) -> dict[str, Any]:
    """Validate provenance, zero qid overlap, and summarize judge vs gold or LLM reference."""
    rows = [
        json.loads(line)
        for line in labeled_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty judge validation file: {labeled_jsonl}")

    # Step 1: validate all labels & disjoint split BEFORE joining judge verdicts.
    validated_rows: list[tuple[int, str, str, bool, dict[str, Any]]] = []
    tune_qids: set[str] = set()
    held_qids: set[str] = set()
    kappa_pairs: list[tuple[bool, bool]] = []
    first_sources: set[str] = set()

    for idx, row in enumerate(rows, 1):
        src = str(row.get("label_source", "")).strip()
        if allow_llm_labels:
            if not (_HUMAN_LABEL_SOURCE_RE.match(src) or src in _ALLOWED_LLM_FIRST_LABEL_SOURCES):
                raise ValueError(
                    f"Line {idx}: invalid label_source {src!r}; "
                    "expected 'human:<id>' or 'claude' with --allow-llm-labels"
                )
        elif not _HUMAN_LABEL_SOURCE_RE.match(src):
            raise ValueError(f"Line {idx}: invalid label_source {src!r}; expected 'human:<id>'")
        first_sources.add(src)
        gold = row.get("gold_faithful")
        if not isinstance(gold, bool):
            raise ValueError(f"Line {idx}: gold_faithful must be a boolean")
        qid = str(row.get("qid", "")).strip()
        if not qid:
            raise ValueError(f"Line {idx}: qid must be non-empty")
        half = str(row.get("split_half", "")).strip()
        if half == "tune":
            tune_qids.add(qid)
        elif half == "held_out":
            held_qids.add(qid)
        else:
            raise ValueError(f"Line {idx}: invalid split_half {half!r}")

        sec_src = str(row.get("second_label_source", "")).strip()
        sec_gold = row.get("second_gold_faithful")
        if sec_src or sec_gold is not None:
            if not _HUMAN_LABEL_SOURCE_RE.match(sec_src) or sec_src == src:
                raise ValueError(
                    f"Line {idx}: second_label_source must be a distinct 'human:<id>', "
                    f"got {sec_src!r}"
                )
            if not isinstance(sec_gold, bool):
                raise ValueError(f"Line {idx}: second_gold_faithful must be a boolean")
            kappa_pairs.append((gold, sec_gold))
        validated_rows.append((idx, qid, half, gold, row))

    overlap = sorted(tune_qids & held_qids)
    if overlap:
        raise ValueError(f"qid overlap between tune and held_out: {overlap[:5]}")

    # Step 2: join judge_pred from per_query_dev (faithfulness.passed) only after labels validate.
    pq_by_qid: dict[str, dict[str, Any]] | None = None
    if per_query_dev is not None:
        pq_by_qid = {}
        for line in per_query_dev.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            rec_qid = str(rec.get("qid", "")).strip()
            if rec_qid:
                pq_by_qid[rec_qid] = rec

    tune_pairs: list[tuple[bool, bool]] = []
    held_pairs: list[tuple[bool, bool]] = []
    for idx, qid, half, gold, row in validated_rows:
        if pq_by_qid is not None:
            if qid not in pq_by_qid:
                raise ValueError(
                    f"Line {idx}: qid {qid!r} not found in per-query file {per_query_dev}"
                )
            faith = pq_by_qid[qid].get("faithfulness")
            if not isinstance(faith, dict) or not isinstance(faith.get("passed"), bool):
                raise ValueError(
                    f"Line {idx}: qid {qid!r} missing boolean faithfulness.passed "
                    f"in {per_query_dev}"
                )
            pred = faith["passed"]
        else:
            raw_pred = row.get(pred_field)
            if not isinstance(raw_pred, bool):
                raise ValueError(
                    f"Line {idx}: missing boolean {pred_field}; pass --per-query-dev to join "
                    f"faithfulness.passed by qid"
                )
            pred = raw_pred
        if half == "tune":
            tune_pairs.append((gold, pred))
        else:
            held_pairs.append((gold, pred))

    if allow_llm_labels:
        all_pairs = [*tune_pairs, *held_pairs]
        llm_sources = sorted(s for s in first_sources if s in _ALLOWED_LLM_FIRST_LABEL_SOURCES)
        ref_labeller = (
            llm_sources[0]
            if len(llm_sources) == 1
            else (",".join(llm_sources) if llm_sources else None)
        )
        kappa_value: dict[str, Any] | None = (
            compute_cohens_kappa(kappa_pairs) if kappa_pairs else None
        )
        second_status = (
            "human_second_labeller_present" if kappa_pairs else "pending_human_second_labeller"
        )
        return {
            "schema_version": "2.0",
            "kind": "judge_reference_agreement",
            "human_evidence": False,
            "reference_labeller": ref_labeller,
            "label_sources": sorted(first_sources),
            "labels_file": str(labeled_jsonl),
            "per_query_file": str(per_query_dev) if per_query_dev is not None else None,
            "note": (
                "Agreement with LLM reference labeller; not human evidence and not TPR/TNR "
                "against human gold. Independent human second labeller still required for "
                "the 50 kappa rows (DEV-009)."
            ),
            "total_labeled": len(rows),
            "qid_overlap_count": 0,
            "overall": compute_reference_agreement(all_pairs),
            "tune": compute_reference_agreement(tune_pairs),
            "held_out": compute_reference_agreement(held_pairs),
            "inter_annotator_kappa": kappa_value,
            "second_labeller_status": second_status,
        }

    tune_metrics = compute_tpr_tnr(tune_pairs)
    held_metrics = compute_tpr_tnr(held_pairs)
    kappa = compute_cohens_kappa(kappa_pairs)
    all_preds = [pred for _, pred in (*tune_pairs, *held_pairs)]
    obs_rate = (
        float(observed_pos_rate)
        if observed_pos_rate is not None
        else (sum(all_preds) / len(all_preds) if all_preds else 0.0)
    )
    rg = rogan_gladen_prevalence(
        obs_rate, tpr=float(held_metrics["tpr"]), tnr=float(held_metrics["tnr"])
    )
    keep_exact_primary = bool(
        float(held_metrics["tpr"]) < 0.80 or float(held_metrics["tnr"]) < 0.80
    )
    return {
        "schema_version": "2.0",
        "human_evidence": True,
        "total_labeled": len(rows),
        "qid_overlap_count": 0,
        "tune": tune_metrics,
        "held_out": held_metrics,
        "inter_annotator_kappa": kappa,
        "rogan_gladen_adjusted_pos_rate": rg,
        "keep_exact_match_primary": keep_exact_primary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build/label/validate DEV faithfulness judge.")
    parser.add_argument(
        "--labels", type=Path, default=Path("evals/labels/faithfulness_dev_100.jsonl")
    )
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--per-query-dev", type=Path, default=None)
    parser.add_argument("--build-dev-labels", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--v2-export", action="store_true")
    parser.add_argument("--v2-summarize", action="store_true")
    parser.add_argument("--allow-llm-labels", action="store_true")
    parser.add_argument("--sample-size", type=int, default=150)
    parser.add_argument("--kappa-size", type=int, default=50)
    parser.add_argument("--kappa-false-target", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.allow_llm_labels and not args.v2_summarize:
        raise ValueError("--allow-llm-labels is only supported with --v2-summarize")

    if args.v2_export:
        if args.per_query_dev is None:
            raise ValueError("--per-query-dev is required with --v2-export")
        settings = Settings()
        recs = [
            json.loads(line)
            for line in args.per_query_dev.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        summary = export_blind_label_batch(
            recs,
            args.labels,
            sample_size=args.sample_size,
            second_annotator_size=args.kappa_size,
            seed=args.seed,
            eval_database_url=settings.eval_database_url.get_secret_value(),
            kappa_false_target=args.kappa_false_target,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.v2_summarize:
        if args.allow_llm_labels:
            report_path = args.report if args.report is not None else DEFAULT_V2_LLM_REPORT_PATH
            if report_path.name == _CANONICAL_HUMAN_V2_REPORT_NAME:
                raise ValueError(
                    f"Refusing to write non-human-evidence report to human-gold path {report_path}"
                )
        else:
            report_path = args.report if args.report is not None else DEFAULT_V1_REPORT_PATH
        v2_rep = summarize_v2_judge_validation(
            args.labels,
            per_query_dev=args.per_query_dev,
            allow_llm_labels=args.allow_llm_labels,
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(v2_rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(v2_rep, indent=2))
        return 0

    settings = Settings()
    if args.build_dev_labels:
        if args.per_query_dev is None:
            raise ValueError("--per-query-dev is required with --build-dev-labels")
        items = asyncio.run(
            build_dev_validation_labels(
                settings=settings,
                per_query_dev_path=args.per_query_dev,
                out_path=args.labels,
            )
        )
        print(f"Wrote {len(items)} DEV faithfulness validation items to {args.labels}")

    if args.interactive:
        run_interactive_labeler(labels_path=args.labels)

    if args.validate:
        judge_model = settings.judge_model or settings.llm_model
        judge_llm = build_llm_client(settings, model_override=judge_model)
        report_path = args.report if args.report is not None else DEFAULT_V1_REPORT_PATH
        report = asyncio.run(
            validate_judge_on_labels(
                llm=judge_llm,
                labels_path=args.labels,
                report_path=report_path,
                iterations=args.iterations,
            )
        )
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
