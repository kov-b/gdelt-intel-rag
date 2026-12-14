#!/usr/bin/env python3
"""Minimal Vertex AI Gemini smoke script (Z4.1) with dry-run support."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gdelt_intel.config import Settings
from gdelt_intel.llm import GeminiLLMClient, PricingCatalog, build_llm_client


def _fake_vertex_client(model_reply: str = "OK") -> GeminiLLMClient:
    class _FakeModels:
        async def generate_content(
            self, *, model: str, contents: str, config: Any
        ) -> SimpleNamespace:
            del model, contents, config
            return SimpleNamespace(
                text=model_reply,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=12,
                    candidates_token_count=2,
                    thoughts_token_count=0,
                ),
            )

    return GeminiLLMClient(
        model="gemini-3.5-flash-lite",
        vertexai=True,
        project="dry-run-project",
        location="us-central1",
        client=SimpleNamespace(aio=SimpleNamespace(models=_FakeModels())),
    )


async def _run_smoke(dry_run: bool, model_override: str | None) -> dict[str, Any]:
    settings = Settings()
    model = model_override or settings.llm_model or "gemini-3.5-flash-lite"
    if dry_run:
        llm: Any = _fake_vertex_client()
        mode = "dry_run_fake_vertex"
        project = "dry-run-project"
        location = settings.vertex_location
    else:
        vertex_settings = settings.model_copy(update={"llm_provider": "vertex", "llm_model": model})
        llm = build_llm_client(vertex_settings)
        mode = "live_vertex_adc"
        project = vertex_settings.vertex_project or vertex_settings.gcp_project_id or ""
        location = vertex_settings.vertex_location or vertex_settings.gcp_region

    text, usage = await llm.generate_text(
        prompt="Reply with the single word READY.",
        max_output_tokens=16,
        temperature=0.0,
    )
    catalog = PricingCatalog.load()
    cost_usd = catalog.compute_cost_usd(usage, provider="vertex")
    return {
        "schema_version": "1.0",
        "kind": "vertex_smoke",
        "mode": mode,
        "checked_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project": project,
        "location": location,
        "model": usage.model,
        "response_text": text,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "latency_ms": usage.latency_ms,
        "estimated_cost_usd": cost_usd,
        "status": "PASS" if text.strip() else "FAIL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Vertex AI Gemini connectivity & cost.")
    parser.add_argument("--dry-run", action="store_true", help="Use local fake client without GCP")
    parser.add_argument("--model", default=None, help="Override Gemini model identifier")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    report = asyncio.run(_run_smoke(dry_run=args.dry_run, model_override=args.model))
    ts = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out or Path(f"reports/deploy/vertex_smoke_{ts}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[vertex_smoke] mode={report['mode']} status={report['status']} -> {out_path}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
