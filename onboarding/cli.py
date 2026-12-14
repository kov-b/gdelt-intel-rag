"""Customer onboarding and eval-on-your-data CLI (`python -m onboarding.cli`)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.config import Settings
from gdelt_intel.db.pool import DatabasePools
from gdelt_intel.governance.pii import PiiPolicy
from gdelt_intel.ingestion.embedder import FastEmbedder
from onboarding.connector import discover_folder_documents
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

    data = report.model_dump(mode="json")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Forward-Deployed tenant onboarding CLI (§E2).")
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
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
