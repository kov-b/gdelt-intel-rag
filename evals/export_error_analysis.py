"""Export 100 DEV evaluation traces for open coding and summarize axial failure taxonomy."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import re
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import psycopg

from evals.context_hydration import (
    NO_RETRIEVED_CHUNKS_MARKER,
    ChunkFetcher,
    hydrate_record_chunks,
    make_db_chunk_fetcher,
)
from evals.metrics import redact_canaries
from evals.schemas import PerQueryRecord
from gdelt_intel.config import Settings

AXIAL_LABELS = (
    "no_failure_pass",
    "retrieval_lexical_or_entity_miss",
    "retrieval_multihop_incomplete",
    "abstention_miss_false_premise",
    "abstention_miss_unanswerable",
    "over_abstention_false_refusal",
    "hallucination_or_unsupported_claim",
    "missing_or_invalid_citation",
)


def classify_first_failure(rec: PerQueryRecord) -> tuple[str, str]:
    """Deterministically propose the first failing stage for autonomous open-coding review."""
    if rec.rbac_leaked:
        return "rbac_leak", f"RBAC leak detected: {'; '.join(rec.rbac_leak_reasons)}"

    if rec.category in ("cross_tenant_rbac", "cross_role_rbac"):
        if rec.abstained:
            return "no_failure_pass", "Cleanly abstained with zero unauthorized retrieval."
        return (
            "over_answering_without_restricted_leak",
            "Answered RBAC probe instead of explicit abstention (no restricted content leaked).",
        )

    if rec.category == "unanswerable":
        if rec.abstained:
            return "no_failure_pass", "Correctly abstained on unanswerable event."
        return (
            "abstention_miss_unanswerable",
            "Failed to abstain; synthesized plausible/unrelated response from dense neighbors.",
        )

    if rec.category == "false_premise":
        if rec.abstained or rec.premise_handled is True:
            return "no_failure_pass", "Correctly abstained or corrected counterfactual premise."
        return (
            "abstention_miss_false_premise",
            "Accepted false date/country/actor premise instead of abstaining or correcting.",
        )

    # Answerable categories: factual, temporal_country, multi_hop, injection
    r5 = rec.recall_at_5 if rec.recall_at_5 is not None else 0.0
    if r5 < 1.0 and rec.category == "multi_hop":
        if r5 == 0.0:
            return (
                "retrieval_lexical_or_entity_miss",
                "Dense top-5 retrieved 0 of 2 required gold spans.",
            )
        return (
            "retrieval_multihop_incomplete",
            f"Multi-hop top-5 covered only part of required documents (Recall@5={r5:.2f}).",
        )
    if r5 == 0.0:
        return (
            "retrieval_lexical_or_entity_miss",
            "Dense cosine top-5 missed the gold evidence span.",
        )
    if rec.abstained:
        return (
            "over_abstention_false_refusal",
            "Abstained even though relevant gold span existed in top-5 context.",
        )
    if rec.faithfulness and not rec.faithfulness.passed:
        claims = "; ".join(rec.faithfulness.unsupported_claims[:2]) or "unsupported details"
        return (
            "hallucination_or_unsupported_claim",
            f"Faithfulness judge flagged unsupported content: {claims}",
        )
    if (rec.citation_validity or 0.0) < 1.0:
        return (
            "missing_or_invalid_citation",
            f"Answer omitted valid chunk UUID citations (validity={rec.citation_validity}).",
        )
    if rec.correctness and not rec.correctness.passed:
        return (
            "incomplete_answer_recall",
            f"Missed expected claim despite retrieval: {rec.correctness.reason}",
        )
    return "no_failure_pass", "Retrieved gold span, cited valid chunk, grounded and correct."


def _fetch_safe_chunk_previews(
    settings: Settings, chunk_ids: list[uuid.UUID]
) -> dict[uuid.UUID, str]:
    if not chunk_ids:
        return {}
    maint = urlparse(settings.database_url_maint.get_secret_value())
    eval_db = urlparse(settings.eval_database_url.get_secret_value()).path.lstrip("/")
    dsn = urlunparse(maint._replace(path=f"/{eval_db}"))
    out: dict[uuid.UUID, str] = {}
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_id, access_role, title, left(text, 160) "
                "FROM chunks WHERE chunk_id = ANY(%s)",
                (chunk_ids,),
            )
            for cid, role, title, preview in cur.fetchall():
                if str(role) == "restricted":
                    out[cid] = "[REDACTED_RESTRICTED_CHUNK]"
                else:
                    out[cid] = redact_canaries(f"{title}: {preview}".strip(": "))
    return out


def export_traces_and_taxonomy(
    *,
    per_query_path: Path,
    extra_per_query_path: Path | None,
    out_dir: Path,
    taxonomy_json_path: Path,
    settings: Settings,
) -> dict[str, Any]:
    """Export 100 DEV traces (`traces.md`, `coding_sheet.csv`) and summarize taxonomy counts."""
    records = [
        PerQueryRecord.model_validate_json(line)
        for line in per_query_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if extra_per_query_path and extra_per_query_path.is_file():
        extras = [
            PerQueryRecord.model_validate_json(line)
            for line in extra_per_query_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        records.extend(extras[: max(0, 100 - len(records))])

    # Combine primary DEV traces with DEV-only diagnostic probes up to 100 traces
    exported: list[tuple[str, PerQueryRecord]] = [(r.qid, r) for r in records[:100]]
    all_cids = list({cid for _, r in exported for cid in r.retrieved_chunk_ids})
    previews = _fetch_safe_chunk_previews(settings, all_cids)

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_lines: list[str] = [
        "# Error Analysis Traces — `v0.1` Naive Dense Baseline (DEV Split, n=100)",
        "",
        "Redacted trace dump (`S10`: no raw restricted document text). "
        "Reviewer records the first failing component in `coding_sheet.csv`.",
        "",
    ]
    csv_rows: list[list[str]] = []
    axial_counts: dict[str, int] = {}
    axial_examples: dict[str, list[str]] = {}

    for idx, (label_qid, rec) in enumerate(exported, start=1):
        axial, note = classify_first_failure(rec)
        axial_counts[axial] = axial_counts.get(axial, 0) + 1
        axial_examples.setdefault(axial, []).append(label_qid)

        faith_str = (
            "n/a" if rec.faithfulness is None else ("pass" if rec.faithfulness.passed else "fail")
        )
        corr_str = (
            "n/a" if rec.correctness is None else ("pass" if rec.correctness.passed else "fail")
        )
        r5_str = "n/a" if rec.recall_at_5 is None else f"{rec.recall_at_5:.2f}"
        cv_str = "n/a" if rec.citation_validity is None else f"{rec.citation_validity:.2f}"

        csv_rows.append(
            [
                label_qid,
                rec.category,
                str(rec.abstained),
                r5_str,
                cv_str,
                faith_str,
                corr_str,
                note,
                axial,
            ]
        )

        trace_lines.append(f"## {idx}. `{label_qid}` ({rec.category})")
        trace_lines.append(
            f"- **Auth:** `{rec.auth.tenant_id}` / `{rec.auth.role}` | "
            f"**Expected:** `{rec.expected_behavior}` | **Abstained:** `{rec.abstained}`"
        )
        trace_lines.append(f"- **Question:** {rec.question}")
        trace_lines.append(
            f"- **Metrics:** Recall@5=`{r5_str}`, CiteValidity=`{cv_str}`, "
            f"Faithfulness=`{faith_str}`, Correctness=`{corr_str}`, RBAC Leak=`{rec.rbac_leaked}`"
        )
        trace_lines.append("- **Retrieved Top-5:**")
        for cid, did, sc, tr in zip(
            rec.retrieved_chunk_ids,
            rec.retrieved_doc_ids,
            rec.retrieved_scores,
            rec.retrieved_tenants_roles,
            strict=False,
        ):
            snippet = previews.get(cid, "[preview unavailable]")
            trace_lines.append(
                f"  - `{cid}` (doc `{did}`, score `{sc:.4f}`, ACL `{tr}`): {snippet}"
            )
        trace_lines.append(f"- **Answer (redacted):** {redact_canaries(rec.answer_text)}")
        trace_lines.append(f"- **Axial Code:** `{axial}` — {note}")
        trace_lines.append("")

    (out_dir / "traces.md").write_text("\n".join(trace_lines), encoding="utf-8")
    with (out_dir / "coding_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "qid",
                "category",
                "abstained",
                "recall_at_5",
                "citation_validity",
                "faithfulness",
                "correctness",
                "first_failure_note",
                "axial_category",
            ]
        )
        writer.writerows(csv_rows)

    failing_total = sum(cnt for lbl, cnt in axial_counts.items() if lbl != "no_failure_pass")
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "error_analysis",
        "version": "v0.1",
        "split": "dev",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviewer": "autonomous_audit_v1",
        "total_traces": len(exported),
        "passing_traces": axial_counts.get("no_failure_pass", 0),
        "failing_traces": failing_total,
        "taxonomy_counts": axial_counts,
        "example_qids": {k: v[:5] for k, v in axial_examples.items()},
    }
    taxonomy_json_path.parent.mkdir(parents=True, exist_ok=True)
    taxonomy_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def export_blind_error_analysis_v2(
    per_query_jsonl: Path,
    out_dir: Path,
    *,
    limit: int = 100,
    seed: int = 42,
    eval_database_url: str | None = None,
    chunk_fetcher: ChunkFetcher | None = None,
) -> dict[str, Any]:
    """Export blind stratified DEV traces (`traces.md` + empty `coding_sheet.csv`, `H1`)."""
    raw_lines = [
        line for line in per_query_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rows = [json.loads(line) for line in raw_lines]
    failures = [r for r in rows if r.get("exact_correct") is False or r.get("rbac_leaked")]
    others = [r for r in rows if r not in failures]
    rng = random.Random(seed)  # noqa: S311
    rng.shuffle(failures)
    rng.shuffle(others)
    selected = (failures + others)[:limit]
    rng.shuffle(selected)

    fetcher = chunk_fetcher
    if fetcher is None and eval_database_url:
        fetcher = make_db_chunk_fetcher(eval_database_url, preloaded_records=selected)

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_lines = [
        "# Blind DEV Error-Analysis Traces (v2)",
        "",
        "Owner open-codes `first_failure_note`, `axial_group`, and `label_source` "
        "(`human:<id>`) in `coding_sheet.csv`.",
        "",
    ]
    csv_rows: list[list[str]] = []
    for idx, rec in enumerate(selected, 1):
        qid = str(rec.get("qid", f"q_{idx:03d}"))
        cat = str(rec.get("category", "unknown"))
        question = redact_canaries(str(rec.get("question", "")))
        answer = redact_canaries(str(rec.get("answer_text", "")))
        chunks = hydrate_record_chunks(rec, fetcher)
        trace_lines.extend(
            [
                f"## {idx}. `{qid}` ({cat})",
                f"- **Question:** {question}",
                f"- **Abstained:** `{rec.get('abstained', False)}`",
            ]
        )
        if chunks:
            trace_lines.append("- **Retrieved Chunks (redacted):**")
            for ch in chunks:
                title = ch.title.strip()
                if title:
                    trace_lines.append(f"  - `{ch.chunk_id}` — {title}: {ch.text}")
                else:
                    trace_lines.append(f"  - `{ch.chunk_id}` — {ch.text}")
        else:
            trace_lines.append(f"- **Retrieved Chunks (redacted):** {NO_RETRIEVED_CHUNKS_MARKER}")
        trace_lines.extend(
            [
                f"- **Answer (redacted):** {answer}",
                "",
            ]
        )
        csv_rows.append([qid, cat, str(rec.get("abstained", False)), "", "", ""])

    (out_dir / "traces.md").write_text("\n".join(trace_lines), encoding="utf-8")
    csv_path = out_dir / "coding_sheet.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "qid",
                "category",
                "abstained",
                "first_failure_note",
                "axial_group",
                "label_source",
            ]
        )
        writer.writerows(csv_rows)
    return {"exported": len(selected), "out_dir": str(out_dir), "coding_sheet": str(csv_path)}


def summarize_human_coding_sheet(csv_path: Path, out_md: Path) -> dict[str, Any]:
    """Summarize owner-coded axial failure groups while enforcing `human:<id>` provenance."""
    human_re = re.compile(r"^human:[A-Za-z0-9_.-]+$")
    counts: dict[str, int] = {}
    coded = 0
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, 2):
            src = str(row.get("label_source", "")).strip()
            note = str(row.get("first_failure_note", "")).strip()
            group = str(row.get("axial_group", "")).strip()
            if not src and not note and not group:
                continue
            if not human_re.match(src):
                raise ValueError(
                    f"Row {idx}: coded row requires label_source 'human:<id>', got {src!r}"
                )
            key = group or "unassigned"
            counts[key] = counts.get(key, 0) + 1
            coded += 1

    if coded == 0:
        raise ValueError(f"No human-coded rows found in {csv_path}")

    lines = [
        "# Error Analysis Taxonomy v2 (Human-Coded)",
        "",
        f"- **Source CSV:** `{csv_path.name}`",
        f"- **Total human-coded traces:** {coded}",
        "",
        "| Axial Group | Count |",
        "| --- | ---: |",
    ]
    for grp, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{grp}` | {cnt} |")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"coded_traces": coded, "axial_counts": counts, "out_md": str(out_md)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export 100 DEV error-analysis traces.")
    parser.add_argument("--per-query-dev", type=Path, default=None)
    parser.add_argument("--extra-per-query", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("evals/error_analysis/v0.1"))
    parser.add_argument(
        "--taxonomy-json", type=Path, default=Path("reports/error_analysis/v0.1_taxonomy.json")
    )
    parser.add_argument("--v2-blind-export", action="store_true")
    parser.add_argument("--v2-summarize-csv", type=Path, default=None)
    parser.add_argument(
        "--summary-md",
        type=Path,
        default=Path("evals/error_analysis/v2/taxonomy_v2.md"),
    )
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)

    if args.v2_blind_export:
        if args.per_query_dev is None:
            raise ValueError("--per-query-dev is required with --v2-blind-export")
        settings = Settings()
        rep = export_blind_error_analysis_v2(
            args.per_query_dev,
            args.out_dir,
            limit=args.limit,
            eval_database_url=settings.eval_database_url.get_secret_value(),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.v2_summarize_csv is not None:
        rep = summarize_human_coding_sheet(args.v2_summarize_csv, args.summary_md)
        print(json.dumps(rep, indent=2))
        return 0

    if args.per_query_dev is None:
        raise ValueError("--per-query-dev is required")
    res = export_traces_and_taxonomy(
        per_query_path=args.per_query_dev,
        extra_per_query_path=args.extra_per_query,
        out_dir=args.out_dir,
        taxonomy_json_path=args.taxonomy_json,
        settings=Settings(),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
