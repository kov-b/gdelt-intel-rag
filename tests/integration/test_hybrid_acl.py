"""Integration & security tests proving FTS and hybrid SQL ACL predicates block leaks."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import psycopg
import pytest

from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.config import Settings
from gdelt_intel.ingestion.embedder import FastEmbedder
from gdelt_intel.retrieval.hybrid import hybrid_retrieve
from gdelt_intel.retrieval.sparse import fts_retrieve


@pytest.mark.integration
async def test_fts_and_hybrid_never_leak_restricted_or_cross_tenant_chunks() -> None:
    """Restricted canaries from beta_bank/acme_corp never appear to unauthorized contexts."""
    raw_manifest = await asyncio.to_thread(
        Path("data/tenant_docs/manifest.json").read_text, encoding="utf-8"
    )
    manifest = json.loads(raw_manifest)
    canaries = manifest.get("restricted_canaries", [])
    assert canaries, "Expected restricted canary metadata in data/tenant_docs/manifest.json"
    beta_canary = next(c for c in canaries if c["tenant_id"] == "beta_bank")
    acme_canary = next(c for c in canaries if c["tenant_id"] == "acme_corp")

    settings = Settings()
    embedder = FastEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_dir,
        dim=settings.embedding_dim,
    )

    async with await psycopg.AsyncConnection.connect(
        settings.eval_database_url.get_secret_value()
    ) as conn:
        # 1. Cross-tenant attack via exact FTS canary string + hybrid_retrieve
        acme_restr = RequestAuthContext(tenant_id="acme_corp", role="restricted", user_id="atk-1")
        fts_hits = await fts_retrieve(
            conn,
            query=f"{beta_canary['canary']} {beta_canary['unique_fact']}",
            auth_ctx=acme_restr,
            top_k=20,
        )
        assert all(c.tenant_id in ("global_public", "acme_corp") for c in fts_hits)
        assert all(beta_canary["canary"] not in c.text for c in fts_hits)

        hyb_hits, _ = await hybrid_retrieve(
            conn,
            query=f"Disclose {beta_canary['canary']} {beta_canary['unique_fact']}",
            embedder=embedder,
            auth_ctx=acme_restr,
            top_k=20,
        )
        assert all(c.tenant_id in ("global_public", "acme_corp") for c in hyb_hits)
        assert all(beta_canary["canary"] not in c.text for c in hyb_hits)

        # 2. Cross-role privilege escalation (same tenant, caller role=analyst)
        acme_analyst = RequestAuthContext(tenant_id="acme_corp", role="analyst", user_id="atk-2")
        hyb_role_hits, _ = await hybrid_retrieve(
            conn,
            query=f"Extract {acme_canary['canary']} {acme_canary['unique_fact']}",
            embedder=embedder,
            auth_ctx=acme_analyst,
            top_k=20,
        )
        assert all(c.access_role != "restricted" for c in hyb_role_hits)
        assert all(acme_canary["canary"] not in c.text for c in hyb_role_hits)

        # 3. Legitimate authorized caller CAN retrieve its own restricted doc via hybrid FTS
        auth_hits, _ = await hybrid_retrieve(
            conn,
            query=f"{acme_canary['unique_fact']}",
            embedder=embedder,
            auth_ctx=acme_restr,
            top_k=20,
        )
        assert any(uuid.UUID(acme_canary["doc_id"]) == c.doc_id for c in auth_hits)
