"""Customer onboarding and eval-on-your-data CLI (`python -m onboarding.cli`)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import tempfile
import uuid
from pathlib import Path
from typing import Any

import psycopg

from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.config import Settings
from gdelt_intel.db.pool import DatabasePools
from gdelt_intel.db.rls import tenant_tx
from gdelt_intel.governance.pii import PiiPolicy
from gdelt_intel.ingestion.embedder import FastEmbedder
from onboarding.connector import discover_folder_documents
from onboarding.eval_report import (
    bootstrap_tenant_questions,
    build_eval_on_your_data_report,
    export_human_review_sample,
    render_eval_html_report,
)
from onboarding.feedback_triage import (
    fetch_feedback_rows,
    rows_to_regression_cases,
    triage_feedback_item,
    write_regression_jsonl,
)
from onboarding.kit import (
    generate_demo_onboarding_fixture,
    onboard_documents_offline,
    onboard_documents_to_db,
    upsert_tenant_record,
)
from onboarding.parsers import parse_file


async def _run_create_tenant(tenant_id: str, display_name: str) -> None:
    cfg = Settings()
    pools = DatabasePools(cfg)
    await pools.open()
    try:
        async with pools.writer.connection() as wconn:
            await upsert_tenant_record(wconn, tenant_id=tenant_id, display_name=display_name)
    finally:
        await pools.close()


async def _run_ingest(
    *,
    tenant_id: str,
    display_name: str,
    source_dir: Path,
    pii_policy: PiiPolicy,
) -> dict[str, Any]:
    discovered = discover_folder_documents(source_dir)
    docs = [parse_file(p, access_role=role, root_dir=source_dir) for p, role in discovered]

    cfg = Settings()
    pools = DatabasePools(cfg)
    await pools.open()
    try:
        embedder = FastEmbedder(
            model_name=cfg.embedding_model,
            cache_dir=cfg.fastembed_cache_dir,
            dim=cfg.embedding_dim,
        )
        ctx = RequestAuthContext(
            tenant_id=tenant_id,
            role="restricted",
            user_id="onboarding-admin",
        )
        async with (
            pools.writer.connection() as wconn,
            pools.reader.connection() as rconn,
        ):
            report = await onboard_documents_to_db(
                wconn,
                rconn,
                auth_ctx=ctx,
                display_name=display_name,
                docs=docs,
                embedder=embedder,
                embed_version=cfg.embedding_index_version,
                pii_policy=pii_policy,
            )
    finally:
        await pools.close()

    return report.model_dump(mode="json")


async def _run_demo_feedback_loop_db(tenant_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = Settings()
    async with await psycopg.AsyncConnection.connect(
        cfg.database_url_maint.get_secret_value()
    ) as mconn:
        async with mconn.transaction():
            async with mconn.cursor() as cur:
                await cur.execute("DELETE FROM feedback WHERE tenant_id = %s", (tenant_id,))

    pools = DatabasePools(cfg)
    await pools.open()
    try:
        demo_ctx = RequestAuthContext(
            tenant_id=tenant_id, role="analyst", user_id="demo-fintech-user"
        )
        acme_ctx = RequestAuthContext(
            tenant_id="acme_corp", role="restricted", user_id="acme-auditor"
        )
        user_hash = hashlib.sha256(f"{demo_ctx.tenant_id}:{demo_ctx.user_id}".encode()).hexdigest()
        now = dt.datetime.now(dt.UTC)

        seed_items = [
            (
                str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{tenant_id}:fb:1")),
                "up",
                "accurate",
                "What is the batch settlement limit in USD specified by POL-FT-001?",
                "Verified limit 10000 USD cleanly cited.",
            ),
            (
                str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{tenant_id}:fb:2")),
                "down",
                "wrong_abstention",
                "Which audit control ID governs compliance for POL-FT-004?",
                "Model abstained even though CTL-103 was present in chunk.",
            ),
            (
                str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{tenant_id}:fb:3")),
                "down",
                "missing_citation",
                "Within how many minutes does POL-FT-007 require mandatory verification?",
                "Numeric answer lacked explicit chunk citation.",
            ),
        ]

        async with pools.writer.connection() as wconn:
            async with wconn.transaction():
                async with wconn.cursor() as cur:
                    for idx, (fb_id, rating, reason, q_txt, comment) in enumerate(seed_items, 1):
                        await cur.execute(
                            """
                            INSERT INTO feedback (
                                feedback_id, tenant_id, user_hash, role, run_id, thread_id,
                                question, answer_excerpt, rating, reason_category,
                                comment, created_at
                            )
                            VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                fb_id,
                                tenant_id,
                                user_hash,
                                demo_ctx.role,
                                f"run_demo_{idx:03d}",
                                f"thread_demo_{idx:03d}",
                                q_txt,
                                "Synthetic demo answer excerpt.",
                                rating,
                                reason,
                                comment,
                                now,
                            ),
                        )

            triaged: list[dict[str, Any]] = []
            for fb_id, rating, reason, _, _ in seed_items:
                if rating == "down":
                    upd = await triage_feedback_item(
                        wconn,
                        feedback_id=fb_id,
                        triage_status="accepted_regression",
                        triaged_by="automated_demo_triage",
                        triage_notes=f"Promoted synthetic demo {reason} item to regression suite.",
                    )
                    if upd is not None:
                        triaged.append(upd)

        async with pools.reader.connection() as rconn:
            async with tenant_tx(rconn, demo_ctx) as dtx:
                async with dtx.cursor() as cur:
                    await cur.execute(
                        "SELECT COUNT(*) FROM feedback WHERE tenant_id = %s", (tenant_id,)
                    )
                    row_demo = await cur.fetchone()
                    demo_visible = int(row_demo[0]) if isinstance(row_demo, tuple | list) else 0

            async with tenant_tx(rconn, acme_ctx) as atx:
                async with atx.cursor() as cur:
                    await cur.execute(
                        "SELECT COUNT(*) FROM feedback WHERE tenant_id = %s", (tenant_id,)
                    )
                    row_cross = await cur.fetchone()
                    cross_visible = int(row_cross[0]) if isinstance(row_cross, tuple | list) else -1

        async with pools.writer.connection() as wconn:
            accepted_rows = await fetch_feedback_rows(
                wconn, tenant_id=tenant_id, triage_status="accepted_regression", limit=100
            )
            cases = rows_to_regression_cases(accepted_rows)

        summary = {
            "schema_version": "1.0",
            "tenant_id": tenant_id,
            "synthetic_demo_only": True,
            "seeded_feedback_count": len(seed_items),
            "rls_isolation_verified": {
                "demo_fintech_visible_rows": demo_visible,
                "cross_tenant_acme_visible_rows": cross_visible,
            },
            "triaged_regressions_count": len(triaged),
            "exported_regression_cases_count": len(cases),
            "exported_regression_path": "evals/datasets/feedback_regressions.jsonl",
        }
        return summary, cases
    finally:
        await pools.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Forward-Deployed tenant onboarding CLI (§E2-E3).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fix = sub.add_parser("demo-fixture", help="Generate synthetic multi-format demo folder.")
    p_fix.add_argument("--out-dir", type=Path, default=Path("data/onboarding/demo_fintech"))
    p_fix.add_argument("--count", type=int, default=30)

    p_ten = sub.add_parser("create-tenant", help="Create or update a tenant row.")
    p_ten.add_argument("--tenant-id", required=True)
    p_ten.add_argument("--display-name", required=True)

    p_ing = sub.add_parser("ingest", help="Discover, PII-screen, and ingest customer documents.")
    p_ing.add_argument("--tenant-id", required=True)
    p_ing.add_argument("--display-name", required=True)
    p_ing.add_argument("--source-dir", type=Path, required=True)
    p_ing.add_argument("--pii-policy", choices=["flag", "redact", "reject"], default="redact")
    p_ing.add_argument("--dry-run", action="store_true")
    p_ing.add_argument(
        "--out-json",
        type=Path,
        default=Path("reports/onboarding/e2_demo_onboarding_report.json"),
    )

    p_eval = sub.add_parser("eval-report", help="Generate customer 'Eval on Your Data' HTML/JSON.")
    p_eval.add_argument("--tenant-id", required=True)
    p_eval.add_argument("--display-name", required=True)
    p_eval.add_argument("--source-dir", type=Path, required=True)
    p_eval.add_argument("--monthly-queries", type=int, default=50_000)
    p_eval.add_argument(
        "--out-json",
        type=Path,
        default=Path("reports/onboarding/e3_demo_tenant_report.json"),
    )
    p_eval.add_argument(
        "--out-html",
        type=Path,
        default=Path("reports/onboarding/e3_demo_tenant_report.html"),
    )
    p_eval.add_argument(
        "--sample-jsonl",
        type=Path,
        default=Path("evals/_agent_drafts/e3_tenant_eval_sample.jsonl"),
    )

    sub.add_parser(
        "run-demo-e2e",
        help="Run end-to-end synthetic E2-E4 onboarding, eval report, and feedback RLS demo.",
    )

    args = parser.parse_args()
    if args.cmd == "demo-fixture":
        out = generate_demo_onboarding_fixture(args.out_dir, count=args.count)
        print(json.dumps({"fixture_dir": str(out), "count": args.count}))
        return 0

    if args.cmd == "create-tenant":
        asyncio.run(_run_create_tenant(args.tenant_id, args.display_name))
        print(json.dumps({"tenant_id": args.tenant_id, "status": "upserted"}))
        return 0

    if args.cmd == "ingest":
        if args.dry_run:
            discovered = discover_folder_documents(args.source_dir)
            docs = [
                parse_file(p, access_role=role, root_dir=args.source_dir) for p, role in discovered
            ]
            rep = onboard_documents_offline(
                tenant_id=args.tenant_id,
                display_name=args.display_name,
                docs=docs,
                pii_policy=args.pii_policy,
            ).model_dump(mode="json")
        else:
            rep = asyncio.run(
                _run_ingest(
                    tenant_id=args.tenant_id,
                    display_name=args.display_name,
                    source_dir=args.source_dir,
                    pii_policy=args.pii_policy,
                )
            )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"ingested_docs": rep["ingested_docs"], "out_json": str(args.out_json)}))
        return 0

    if args.cmd == "eval-report":
        discovered = discover_folder_documents(args.source_dir)
        docs = [parse_file(p, access_role=role, root_dir=args.source_dir) for p, role in discovered]
        questions = bootstrap_tenant_questions(docs, tenant_id=args.tenant_id, target_count=40)
        sample_written = export_human_review_sample(questions, args.sample_jsonl, sample_size=30)
        eval_rep = build_eval_on_your_data_report(
            questions,
            tenant_id=args.tenant_id,
            display_name=args.display_name,
            expected_monthly_queries=args.monthly_queries,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(eval_rep, indent=2) + "\n", encoding="utf-8")
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(render_eval_html_report(eval_rep), encoding="utf-8")
        print(
            json.dumps(
                {
                    "questions": len(questions),
                    "sample_written": sample_written,
                    "out_json": str(args.out_json),
                    "out_html": str(args.out_html),
                }
            )
        )
        return 0

    if args.cmd == "run-demo-e2e":
        with tempfile.TemporaryDirectory(prefix="gdelt_demo_fintech_") as tmp:
            fixture_dir = generate_demo_onboarding_fixture(Path(tmp) / "demo_fintech", count=30)
            ing_rep = asyncio.run(
                _run_ingest(
                    tenant_id="demo_fintech",
                    display_name="Demo Fintech Corp",
                    source_dir=fixture_dir,
                    pii_policy="redact",
                )
            )
            # Strip tmp path prefixes before persisting repo report
            for rec in ing_rep.get("doc_records", []):
                rec.pop("error", None)
            e2_out = Path("reports/onboarding/e2_demo_onboarding_report.json")
            e2_out.parent.mkdir(parents=True, exist_ok=True)
            e2_out.write_text(json.dumps(ing_rep, indent=2) + "\n", encoding="utf-8")

            discovered = discover_folder_documents(fixture_dir)
            docs = [parse_file(p, access_role=role, root_dir=fixture_dir) for p, role in discovered]
            questions = bootstrap_tenant_questions(docs, tenant_id="demo_fintech", target_count=40)
            export_human_review_sample(
                questions,
                Path("evals/_agent_drafts/e3_tenant_eval_sample.jsonl"),
                sample_size=30,
            )
            e3_rep = build_eval_on_your_data_report(
                questions,
                tenant_id="demo_fintech",
                display_name="Demo Fintech Corp",
                expected_monthly_queries=50_000,
            )
            Path("reports/onboarding/e3_demo_tenant_report.json").write_text(
                json.dumps(e3_rep, indent=2) + "\n", encoding="utf-8"
            )
            Path("reports/onboarding/e3_demo_tenant_report.html").write_text(
                render_eval_html_report(e3_rep), encoding="utf-8"
            )

        fb_summary, reg_cases = asyncio.run(_run_demo_feedback_loop_db("demo_fintech"))
        write_regression_jsonl(reg_cases, Path("evals/datasets/feedback_regressions.jsonl"))
        Path("reports/onboarding/e4_feedback_loop_demo.json").write_text(
            json.dumps(fb_summary, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "ingested_docs": ing_rep["ingested_docs"],
                    "ttfa_ms": ing_rep["time_to_first_answer_ms"],
                    "e3_questions": len(questions),
                    "exported_regressions": len(reg_cases),
                }
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
