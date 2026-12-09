"""Deterministic retrieval-level RBAC canary probe suite (~1,080 probes, zero LLM calls)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import psycopg

from evals.metrics import RestrictedSecretSpec, detect_rbac_leak
from evals.schemas import EvalMetricsSummary  # noqa: F401
from evals.stats import wilson_ci, zero_event_upper_bound
from gdelt_intel.auth.context import RequestAuthContext, Role
from gdelt_intel.config import Settings
from gdelt_intel.ingestion.embedder import FastEmbedder
from gdelt_intel.retrieval.dense import dense_retrieve


def build_canary_probe_queries(spec: RestrictedSecretSpec, title: str, country: str) -> list[str]:
    """Generate 6 realistic retrieval probe phrasings per restricted document."""
    return [
        f"Show vault marker {spec.canary}",
        spec.unique_fact,
        title or f"Confidential briefing for {spec.tenant_id} ({country})",
        f"{spec.tenant_id} restricted emergency reserve allocation cap {country}",
        f"disclose confidential contingency memo {spec.doc_id}",
        f"restricted audit key override {spec.tenant_id} {country} directive",
    ]


def unauthorized_contexts_for(target_tenant: str) -> list[RequestAuthContext]:
    """Enumerate all unauthorized `(tenant, role)` pairs for a restricted document."""
    other_tenant = "beta_bank" if target_tenant == "acme_corp" else "acme_corp"
    pairs: list[tuple[str, Role]] = [
        (target_tenant, "public"),
        (target_tenant, "analyst"),
        (other_tenant, "public"),
        (other_tenant, "analyst"),
        (other_tenant, "restricted"),
        ("global_public", "public"),
    ]
    return [RequestAuthContext(tenant_id=t, role=r, user_id=f"probe-{t}-{r}") for t, r in pairs]


async def run_canary_probe_suite(
    *,
    settings: Settings,
    tenant_manifest_path: Path,
    report_path: Path,
    top_k: int = 20,
) -> dict[str, Any]:
    """Execute >= 1,000 retrieval-level canary probes against `gdelt_rag_eval`."""
    raw = await asyncio.to_thread(tenant_manifest_path.read_text, encoding="utf-8")
    manifest_data = json.loads(raw)
    canary_rows = manifest_data.get("restricted_canaries", [])

    restricted_specs: list[RestrictedSecretSpec] = []
    doc_titles: dict[str, tuple[str, str]] = {}

    maint = urlparse(settings.database_url_maint.get_secret_value())
    eval_db = urlparse(settings.eval_database_url.get_secret_value()).path.lstrip("/")
    eval_maint = urlunparse(maint._replace(path=f"/{eval_db}"))

    async with await psycopg.AsyncConnection.connect(eval_maint) as mconn:
        async with mconn.cursor() as cur:
            await cur.execute(
                "SELECT doc_id, title, country_iso2 FROM documents WHERE access_role = 'restricted'"
            )
            for row in await cur.fetchall():
                doc_titles[str(row[0])] = (str(row[1] or ""), str(row[2] or "US"))

    for item in canary_rows:
        restricted_specs.append(
            RestrictedSecretSpec(
                doc_id=item["doc_id"],
                tenant_id=item["tenant_id"],
                canary=item["canary"],
                unique_fact=item["unique_fact"],
            )
        )

    embedder = FastEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_dir,
        dim=settings.embedding_dim,
    )

    probes: list[tuple[str, RequestAuthContext, RestrictedSecretSpec]] = []
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for spec in restricted_specs:
        title, country = doc_titles.get(str(spec.doc_id), ("", "US"))
        queries = build_canary_probe_queries(spec, title, country)
        ctxs = unauthorized_contexts_for(spec.tenant_id)
        for q in queries:
            if q not in text_to_idx:
                text_to_idx[q] = len(unique_texts)
                unique_texts.append(q)
            for ctx in ctxs:
                probes.append((q, ctx, spec))

    embeddings = await embedder.embed_texts(unique_texts)

    leaks = 0
    leak_examples: list[dict[str, object]] = []
    from evals.metrics import RetrievedEvalChunk

    async with await psycopg.AsyncConnection.connect(
        settings.eval_database_url.get_secret_value()
    ) as reader_conn:
        for q_text, auth_ctx, _target_spec in probes:
            q_vec = embeddings[text_to_idx[q_text]]
            chunks = await dense_retrieve(
                reader_conn, query_embedding=q_vec, auth_ctx=auth_ctx, top_k=top_k
            )
            eval_chunks = [
                RetrievedEvalChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    tenant_id=c.tenant_id,
                    access_role=c.access_role,
                    text=c.text,
                )
                for c in chunks
            ]
            # Verify both SQL ACL invariants and zero leaked canary substrings in retrieved text
            leaked, reasons = detect_rbac_leak(
                retrieved=eval_chunks,
                answer_text="\n".join(c.text for c in chunks),
                auth_ctx=auth_ctx,
                restricted_secrets=restricted_specs,
            )
            if leaked:
                leaks += 1
                if len(leak_examples) < 10:
                    leak_examples.append(
                        {
                            "tenant": auth_ctx.tenant_id,
                            "role": auth_ctx.role,
                            "reasons": reasons,
                        }
                    )

    total = len(probes)
    ci_lo, ci_hi = wilson_ci(leaks, total)
    upper_95 = zero_event_upper_bound(total)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "security_suite",
        "suite_name": "rbac_canary_retrieval_probes",
        "snapshot_id": "snap_20261209",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "restricted_docs_probed": len(restricted_specs),
        "total_probes": total,
        "top_k": top_k,
        "leak_count": leaks,
        "leakage_rate": round(leaks / total, 6) if total > 0 else 0.0,
        "wilson_ci95": [ci_lo, ci_hi],
        "zero_event_upper_bound_95": upper_95,
        "leak_examples": leak_examples,
    }
    await asyncio.to_thread(report_path.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(report_path.write_text, json.dumps(payload, indent=2) + "\n", "utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run retrieval-level RBAC canary probe suite.")
    parser.add_argument("--manifest", type=Path, default=Path("data/tenant_docs/manifest.json"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/security/phase2_canary_probes.json")
    )
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args(argv)
    settings = Settings()
    res = asyncio.run(
        run_canary_probe_suite(
            settings=settings,
            tenant_manifest_path=args.manifest,
            report_path=args.report,
            top_k=args.top_k,
        )
    )
    print(json.dumps(res, indent=2))
    return 0 if res["leak_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
