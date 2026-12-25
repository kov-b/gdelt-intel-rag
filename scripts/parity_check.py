#!/usr/bin/env python3
"""Verify benchmarked eval configuration matches production configuration (/parity-check)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from gdelt_intel.api.main import create_app
from gdelt_intel.config import Settings
from gdelt_intel.config_hash import (
    build_canonical_config,
    compute_config_hash,
    diff_canonical_configs,
)


async def _fetch_version_remote(url: str) -> dict[str, Any]:
    target = f"{url.rstrip('/')}/version"
    headers: dict[str, str] = {}
    id_tok = os.getenv("CLOUD_RUN_ID_TOKEN", "").strip()
    if id_tok:
        headers["X-Serverless-Authorization"] = f"Bearer {id_tok}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(target, headers=headers)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"Expected JSON object from {target}")
        return dict(payload)


async def _fetch_version_local_asgi(settings: Settings) -> dict[str, Any]:
    app = create_app(settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://parity-local.test",
        timeout=10.0,
    ) as client:
        resp = await client.get("/version")
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Expected JSON object from local /version")
        return dict(payload)


def run_parity_check(
    *,
    results_path: Path,
    url: str | None = None,
    local_asgi: bool = False,
    out_dir: Path = Path("reports/parity"),
    settings: Settings | None = None,
) -> tuple[dict[str, Any], Path]:
    """Compare local Settings, eval results JSON, and live/ASGI `/version` config hashes."""
    active_settings = settings or Settings()
    local_hash = compute_config_hash(active_settings)
    local_cfg = build_canonical_config(active_settings)

    eval_payload = json.loads(results_path.read_text(encoding="utf-8"))
    eval_hash = str(eval_payload.get("config_hash") or "")
    eval_cfg = dict(eval_payload.get("config_summary") or {})

    deployed_payload: dict[str, Any] | None = None
    if url:
        deployed_payload = asyncio.run(_fetch_version_remote(url))
    elif local_asgi:
        deployed_payload = asyncio.run(_fetch_version_local_asgi(active_settings))

    deployed_hash = str(deployed_payload.get("config_hash") or "") if deployed_payload else None
    deployed_cfg = dict(deployed_payload.get("config_summary") or {}) if deployed_payload else {}

    diffs: dict[str, list[dict[str, Any]]] = {}
    if not eval_hash:
        diffs["eval_missing_hash"] = [
            {"key": "config_hash", "eval": "", "prod": local_hash},
        ]
    elif eval_hash != local_hash:
        diffs["eval_vs_local"] = diff_canonical_configs(eval_cfg, local_cfg) or [
            {"key": "config_hash", "eval": eval_hash, "prod": local_hash}
        ]

    if deployed_payload is not None and deployed_hash != eval_hash:
        diffs["eval_vs_deployed"] = diff_canonical_configs(eval_cfg, deployed_cfg) or [
            {"key": "config_hash", "eval": eval_hash, "prod": deployed_hash}
        ]

    if deployed_payload is not None and deployed_hash != local_hash:
        diffs["local_vs_deployed"] = diff_canonical_configs(local_cfg, deployed_cfg) or [
            {"key": "config_hash", "eval": local_hash, "prod": deployed_hash}
        ]

    passed = bool(eval_hash) and not diffs
    ts = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"parity_{ts}.json"

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "parity_check",
        "checked_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_file": str(results_path),
        "target_url": url or ("local_asgi" if local_asgi else None),
        "local_config_hash": local_hash,
        "eval_config_hash": eval_hash or None,
        "deployed_config_hash": deployed_hash,
        "status": "PASS" if passed else "FAIL",
        "diffs": diffs,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report, out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify eval results config_hash matches current and deployed /version."
    )
    parser.add_argument("--results", type=Path, required=True, help="Eval results JSON path")
    parser.add_argument("--url", type=str, default=None, help="Deployed API base URL")
    parser.add_argument(
        "--local-asgi",
        action="store_true",
        help="Inspect create_app() GET /version via local ASGI transport",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/parity"))
    args = parser.parse_args(argv)

    report, out_path = run_parity_check(
        results_path=args.results,
        url=args.url,
        local_asgi=args.local_asgi,
        out_dir=args.out_dir,
    )
    print(f"[parity_check] status={report['status']} -> {out_path}")
    if report["status"] != "PASS":
        print(json.dumps(report["diffs"], indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
