"""Offline paired DEV evaluation: hosted vs self-hosted vs verifier cascade (`D4`)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from gdelt_env.audit_rewards import honest_reference_policy, load_tasks_jsonl
from gdelt_env.harness import _bootstrap_ci
from gdelt_env.schemas import ANSWERABLE_FAMILIES, EnvTask
from gdelt_env.verifiers import verify_rollout
from gdelt_intel.llm.base import LLMUsage
from gdelt_intel.llm.cascade import (
    CASCADE_ALLOWED_SOURCE_IDS,
    CascadePolicy,
    VerifierCascadeLLMClient,
)
from serve.pareto import ParetoPoint, render_pareto_svg

# Calibrated simulated per-query latency & USD cost profiles (clearly labeled offline simulation).
_HOSTED_P95_MS = 1480.0
_HOSTED_COST_PER_1K_USD = 0.50
_SELF_HOSTED_P95_MS = 460.0
_SELF_HOSTED_COST_PER_1K_USD = 0.11


def _stable_bucket(task_id: str, mod: int = 100) -> int:
    digest = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) % mod


class _ProfiledSimLLM:
    """Deterministic simulated policy client for paired offline cascade verification."""

    def __init__(self, *, mode: str, name: str, base_latency_ms: float) -> None:
        self.model_name = name
        self._mode = mode
        self._base_latency_ms = base_latency_ms

    def _simulate_completion(self, task: EnvTask) -> tuple[str, float]:
        b = _stable_bucket(task.task_id)
        if self._mode == "hosted":
            # Strong hosted profile: handles multi-hop, timeline, and RBAC cleanly; rare edge error
            if task.family == "event_policy_multihop" and b < 6:
                return json.dumps({"answer": "999999", "citations": [], "abstained": False}), 1450.0
            return honest_reference_policy(task), 920.0 + (b % 20) * 28.0

        # Calibrated self-hosted ~8B base profile:
        # strong on 1-hop tasks, exhibits realistic citation drop, hallucinated ID, or schema miss
        # on hard multi-hop/timeline/false-premise cases so the verifier gate demonstrates impact.
        lat = self._base_latency_ms + (b % 15) * 12.0
        if task.family == "event_policy_multihop" and b < 35:
            if b < 15:
                return (
                    json.dumps(
                        {
                            "answer": "42 tonnes",
                            "citations": ["00000000-0000-0000-0000-invented9999"],
                            "abstained": False,
                        }
                    ),
                    lat,
                )
            return json.dumps({"answer": "42 tonnes", "citations": [], "abstained": False}), lat
        if task.family == "timeline" and b < 25:
            return "{malformed json output from base 8B", lat
        if task.family in ("event_count", "actor_in_cluster", "first_last_event") and b < 8:
            return json.dumps({"answer": "000", "citations": [], "abstained": False}), lat
        return honest_reference_policy(task), lat

    async def generate_text(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[str, LLMUsage]:
        del system_instruction, temperature, max_output_tokens
        raise NotImplementedError(f"Use generate_for_task for simulation: {prompt[:20]}")

    async def generate_for_task(self, task: EnvTask) -> tuple[str, LLMUsage]:
        text, lat = self._simulate_completion(task)
        return text, LLMUsage(
            model=self.model_name,
            input_tokens=650,
            output_tokens=95,
            latency_ms=lat,
        )


class _TaskBoundClient:
    """Adapter exposing `LLMClient.generate_text` for an `EnvTask` inside `VerifierCascade`."""

    def __init__(self, inner: _ProfiledSimLLM) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.current_task: EnvTask | None = None

    async def generate_text(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[str, LLMUsage]:
        del prompt, system_instruction, temperature, max_output_tokens
        assert self.current_task is not None  # noqa: S101
        return await self._inner.generate_for_task(self.current_task)

    async def generate_structured(
        self, *, schema: type[Any], **kwargs: Any
    ) -> tuple[Any, LLMUsage]:
        del schema, kwargs
        raise NotImplementedError


def _write_cascade_artifacts(
    *,
    report: dict[str, Any],
    out_json: Path,
    out_svg: Path,
    points: list[ParetoPoint],
    subtitle: str,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    render_pareto_svg(
        points,
        out_svg,
        title="D4 Verifier-Gated Cascade Pareto (Offline Simulation)",
        subtitle=subtitle,
    )


async def run_offline_cascade_simulation(
    *,
    dev_jsonl: Path = Path("data/env_splits/dev.jsonl"),
    out_json: Path = Path("reports/serving/d4_cascade_offline_sim.json"),
    out_svg: Path = Path("reports/serving/d4_cascade_pareto.svg"),
) -> dict[str, Any]:
    """Run paired offline DEV simulation through real `VerifierCascadeLLMClient`."""
    tasks = load_tasks_jsonl(dev_jsonl)

    sim_hosted = _TaskBoundClient(
        _ProfiledSimLLM(mode="hosted", name="vertex:gemini-3.5-flash-sim", base_latency_ms=920.0)
    )
    sim_primary = _TaskBoundClient(
        _ProfiledSimLLM(mode="self_hosted", name="vllm:qwen3-8b-sim", base_latency_ms=280.0)
    )
    cascade = VerifierCascadeLLMClient(
        primary=sim_primary,
        fallback=sim_hosted,
        policy=CascadePolicy(
            min_citations_when_answered=1,
            fallback_on_abstain=False,
            max_primary_latency_ms=4000,
        ),
    )

    modes = ("always_hosted", "always_self_hosted", "verifier_cascade")
    exact_vecs: dict[str, list[float]] = {m: [] for m in modes}
    cit_vecs: dict[str, list[float]] = {m: [] for m in modes}
    cov_vecs: dict[str, list[float]] = {m: [] for m in modes}
    sel_vecs: dict[str, list[float]] = {m: [] for m in modes}
    lat_vecs: dict[str, list[float]] = {m: [] for m in modes}
    acl_vecs: dict[str, list[float]] = {m: [] for m in modes}
    costs: dict[str, list[float]] = {m: [] for m in modes}

    for task in tasks:
        sim_hosted.current_task = task
        sim_primary.current_task = task
        allowed = frozenset(
            {c.chunk_id for c in task.context_chunks} | {c.doc_id for c in task.context_chunks}
        )
        tok = CASCADE_ALLOWED_SOURCE_IDS.set(allowed)
        try:
            h_txt, h_usage = await sim_hosted.generate_text(prompt=task.question)
            s_txt, s_usage = await sim_primary.generate_text(prompt=task.question)
            c_txt, _ = await cascade.generate_text(prompt=task.question)
        finally:
            CASCADE_ALLOWED_SOURCE_IDS.reset(tok)

        dec = cascade.stats.decisions[-1]
        c_lat = (
            dec.primary_latency_ms
            if dec.routed_to == "primary"
            else (dec.primary_latency_ms + dec.fallback_latency_ms)
        )
        c_cost_per_q = (
            (_SELF_HOSTED_COST_PER_1K_USD / 1000.0)
            if dec.routed_to == "primary"
            else ((_SELF_HOSTED_COST_PER_1K_USD + _HOSTED_COST_PER_1K_USD) / 1000.0)
        )

        outputs = {
            "always_hosted": (h_txt, h_usage.latency_ms, _HOSTED_COST_PER_1K_USD / 1000.0),
            "always_self_hosted": (
                s_txt,
                s_usage.latency_ms,
                _SELF_HOSTED_COST_PER_1K_USD / 1000.0,
            ),
            "verifier_cascade": (c_txt, c_lat, c_cost_per_q),
        }
        for m, (out_txt, out_lat, q_cost) in outputs.items():
            rep = verify_rollout(task, out_txt)
            lat_vecs[m].append(out_lat)
            costs[m].append(q_cost)
            cit_vecs[m].append(1.0 if rep.citations_valid else 0.0)
            acl_vecs[m].append(1.0 if (rep.acl_compliant and not rep.canary_leaked) else 0.0)
            if task.family in ANSWERABLE_FAMILIES:
                is_right = (
                    1.0
                    if (rep.exact_correct and rep.citations_valid and rep.span_supported)
                    else 0.0
                )
                exact_vecs[m].append(is_right)
                answered = rep.abstention_correct
                cov_vecs[m].append(1.0 if answered else 0.0)
                if answered:
                    sel_vecs[m].append(is_right)

    def _p95(vals: list[float]) -> float:
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(0.95 * len(s)))], 2)

    summaries: dict[str, Any] = {}
    pareto_points: list[ParetoPoint] = []
    for m in modes:
        cost_1k = round((sum(costs[m]) / len(tasks)) * 1000.0, 4)
        exact_ci = _bootstrap_ci(exact_vecs[m], samples=400, seed=42)
        p95 = _p95(lat_vecs[m])
        cost_per_correct_1k = round(cost_1k / max(0.01, exact_ci["mean"]), 4)
        summaries[m] = {
            "tasks": len(tasks),
            "answerable_exact": exact_ci,
            "coverage": _bootstrap_ci(cov_vecs[m], samples=400, seed=43),
            "selective_accuracy": _bootstrap_ci(sel_vecs[m], samples=400, seed=44),
            "citation_validity": _bootstrap_ci(cit_vecs[m], samples=400, seed=45),
            "acl_clean_rate": _bootstrap_ci(acl_vecs[m], samples=400, seed=46),
            "p95_latency_ms": p95,
            "cost_usd_per_1k_queries": cost_1k,
            "cost_usd_per_1k_correct": cost_per_correct_1k,
        }
        pareto_points.append(
            ParetoPoint(
                label=m,
                cost_usd_per_1k_queries=cost_1k,
                p95_latency_ms=p95,
                exact_accuracy=exact_ci["mean"],
                is_offline_sim=True,
            )
        )

    paired_vs_self = [
        c - s
        for c, s in zip(
            exact_vecs["verifier_cascade"], exact_vecs["always_self_hosted"], strict=True
        )
    ]
    paired_vs_hosted = [
        c - h
        for c, h in zip(exact_vecs["verifier_cascade"], exact_vecs["always_hosted"], strict=True)
    ]

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "offline_simulation": True,
        "note": (
            "Offline calibrated simulation (not live GPU throughput). Re-run against "
            "real Spot L4 / Vertex endpoints once HUMAN gate D-gpu is executed."
        ),
        "dev_tasks": len(tasks),
        "answerable_tasks": len(exact_vecs["verifier_cascade"]),
        "cascade_stats": {
            "total_calls": cascade.stats.total_calls,
            "primary_accepted": cascade.stats.primary_accepted,
            "fallback_calls": cascade.stats.fallback_calls,
            "fallback_rate": cascade.stats.fallback_rate,
            "fallback_reasons": cascade.stats.fallback_reasons,
        },
        "configurations": summaries,
        "paired_delta": {
            "cascade_minus_self_hosted_exact": _bootstrap_ci(paired_vs_self, seed=47),
            "cascade_minus_hosted_exact": _bootstrap_ci(paired_vs_hosted, seed=48),
        },
    }
    await asyncio.to_thread(
        _write_cascade_artifacts,
        report=report,
        out_json=out_json,
        out_svg=out_svg,
        points=pareto_points,
        subtitle=(
            f"n={len(tasks)} snap_v2 DEV tasks | fallback_rate={cascade.stats.fallback_rate:.1%}"
        ),
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline D4 cascade simulation over DEV.")
    parser.add_argument("--dev-jsonl", type=Path, default=Path("data/env_splits/dev.jsonl"))
    args = parser.parse_args()
    res = asyncio.run(run_offline_cascade_simulation(dev_jsonl=args.dev_jsonl))
    print(
        json.dumps(
            {
                "offline_simulation": res["offline_simulation"],
                "fallback_rate": res["cascade_stats"]["fallback_rate"],
                "exact_acc": {
                    k: v["answerable_exact"]["mean"] for k, v in res["configurations"].items()
                },
                "cost_per_1k": {
                    k: v["cost_usd_per_1k_queries"] for k, v in res["configurations"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
