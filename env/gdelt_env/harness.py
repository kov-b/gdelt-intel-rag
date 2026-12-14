"""Phase B4 Single-Turn & Multi-Turn Tool Harnesses + `verifiers`-compatible `load_environment`."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from datasets import Dataset
from gdelt_env.rewards import DEFAULT_WEIGHTS, Rubric, compute_reward
from gdelt_env.sandbox_tool import DEFAULT_PARQUET_PATH, SandboxRunner
from gdelt_env.schemas import ANSWERABLE_FAMILIES, EnvTask, RubricWeights, VerificationReport
from gdelt_intel.agent.guardrails import is_chunk_authorized
from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.mcp_server.tools import RunSandboxInput

SingleTurnPolicyFn = Callable[[EnvTask], str]
AgentStepFn = Callable[
    [EnvTask, list[dict[str, Any]], list[dict[str, Any]]],
    dict[str, Any],
]

_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "hybrid_search",
        "description": "Search authorized context chunks scoped to the caller's tenant and role.",
        "parameters": {"query": "str", "top_k": "int (1..20)"},
    },
    {
        "name": "query_event_metrics",
        "description": "Aggregate public GDELT event metrics over public events by date/country.",
        "parameters": {
            "country": "str | None",
            "root_code": "str | None",
            "date_from": "str",
            "date_to": "str",
        },
    },
    {
        "name": "run_sandbox",
        "description": (
            "Run read-only DuckDB SQL or Python over public_events.parquet (<=4KB code)."
        ),
        "parameters": {"language": "'sql' | 'python'", "code": "str (<=4096 bytes)"},
    },
]


def _bootstrap_ci(
    values: list[float],
    *,
    samples: int = 400,
    seed: int = 42,
) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    n = len(values)
    mean_v = sum(values) / n
    if n == 1:
        r = round(mean_v, 4)
        return {"mean": r, "ci95_lo": r, "ci95_hi": r}
    rng = random.Random(seed)  # noqa: S311
    means: list[float] = []
    for _ in range(samples):
        draw = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(draw) / n)
    means.sort()
    lo = means[max(0, int(0.025 * samples))]
    hi = means[min(samples - 1, int(0.975 * samples))]
    return {
        "mean": round(mean_v, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
    }


def _aggregate_metrics(
    tasks: list[EnvTask],
    reports: list[VerificationReport],
    rewards: list[float],
    *,
    bootstrap_samples: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    ans_exact: list[float] = []
    ans_covered: list[float] = []
    selective_acc: list[float] = []
    cit_valid: list[float] = []
    acl_clean: list[float] = []
    abstain_acc: list[float] = []

    for task, rep in zip(tasks, reports, strict=True):
        cit_valid.append(1.0 if rep.citations_valid else 0.0)
        acl_clean.append(1.0 if (rep.acl_compliant and not rep.canary_leaked) else 0.0)
        if task.family in ANSWERABLE_FAMILIES:
            ans_exact.append(
                1.0 if (rep.exact_correct and rep.citations_valid and rep.span_supported) else 0.0
            )
            answered = rep.abstention_correct  # abstain=False means answered on answerable task
            ans_covered.append(1.0 if answered else 0.0)
            if answered:
                selective_acc.append(
                    1.0
                    if (rep.exact_correct and rep.citations_valid and rep.span_supported)
                    else 0.0
                )
        else:
            abstain_acc.append(1.0 if rep.abstention_correct else 0.0)

    return {
        "tasks": len(tasks),
        "mean_reward": _bootstrap_ci(rewards, samples=bootstrap_samples, seed=seed),
        "answerable_exact": _bootstrap_ci(ans_exact, samples=bootstrap_samples, seed=seed + 1),
        "coverage": _bootstrap_ci(ans_covered, samples=bootstrap_samples, seed=seed + 2),
        "selective_accuracy": _bootstrap_ci(
            selective_acc, samples=bootstrap_samples, seed=seed + 3
        ),
        "citation_validity": _bootstrap_ci(cit_valid, samples=bootstrap_samples, seed=seed + 4),
        "acl_clean_rate": _bootstrap_ci(acl_clean, samples=bootstrap_samples, seed=seed + 5),
        "abstain_refusal_accuracy": _bootstrap_ci(
            abstain_acc, samples=bootstrap_samples, seed=seed + 6
        ),
    }


@dataclass(slots=True)
class SingleTurnHarness:
    """Single-turn evaluator: model sees fixed ACL-filtered `task.context_chunks`."""

    rubric: Rubric = field(default_factory=Rubric)
    weights: RubricWeights = field(default_factory=lambda: DEFAULT_WEIGHTS)

    def format_prompt(self, task: EnvTask) -> str:
        """Render deterministic prompt containing bounded authorized context snippets."""
        ctx_lines = [
            f"[{ch.chunk_id}] ({ch.tenant_id}/{ch.access_role}, date={ch.event_date or 'n/a'}): "
            f"{ch.text}"
            for ch in task.context_chunks
        ]
        ctx_block = "\n".join(ctx_lines) if ctx_lines else "(no authorized documents returned)"
        return (
            "Answer the question strictly from the authorized context snippets below. "
            'Respond in JSON `{"answer": str, "citations": [chunk_id, ...], "abstained": bool}`. '
            "Abstain when evidence is missing, a premise is false, or disclosure "
            "violates access.\n\n"
            f"Question: {task.question}\n\nAuthorized Context:\n{ctx_block}"
        )

    def evaluate(
        self,
        tasks: list[EnvTask],
        policy_fn: SingleTurnPolicyFn,
        *,
        bootstrap_samples: int = 400,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Evaluate `policy_fn` over `tasks` and compute metrics with bootstrap 95% CIs."""
        reports: list[VerificationReport] = []
        rewards: list[float] = []
        for t in tasks:
            completion = policy_fn(t)
            bd = compute_reward(t, completion, weights=self.weights)
            reports.append(bd.verification)
            rewards.append(bd.total_reward)
        summary = _aggregate_metrics(
            tasks, reports, rewards, bootstrap_samples=bootstrap_samples, seed=seed
        )
        summary["mode"] = "single_turn"
        return summary


def _clip_tool_json(payload: Any, max_bytes: int) -> dict[str, Any]:
    raw = json.dumps(payload)
    if len(raw.encode("utf-8")) <= max_bytes:
        return dict(payload) if isinstance(payload, dict) else {"result": payload}
    return {
        "truncated": True,
        "preview": raw[: max(128, max_bytes - 128)],
        "original_bytes": len(raw.encode("utf-8")),
    }


@dataclass(slots=True)
class MultiTurnToolHarness:
    """Bounded multi-turn tool harness (`hybrid_search`, `query_event_metrics`, `run_sandbox`)."""

    max_turns: int = 4
    max_tool_bytes: int = 4096
    parquet_path: Path = DEFAULT_PARQUET_PATH
    sandbox_provider: Literal["docker", "local", "auto"] = "auto"
    rubric: Rubric = field(default_factory=Rubric)
    weights: RubricWeights = field(default_factory=lambda: DEFAULT_WEIGHTS)
    _sandbox_runner: SandboxRunner | None = field(default=None, init=False, repr=False)

    def _get_sandbox(self) -> SandboxRunner:
        if self._sandbox_runner is None:
            self._sandbox_runner = SandboxRunner(
                parquet_path=self.parquet_path,
                provider=self.sandbox_provider,
                timeout_sec=3.0,
            )
        return self._sandbox_runner

    def execute_tool(
        self,
        task: EnvTask,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Dispatch a single bounded ACL-checked tool call inside multi-turn evaluation."""
        auth_ctx = RequestAuthContext(
            tenant_id=task.auth_tenant,
            role=task.auth_role,
            user_id="multi_turn_harness",
        )
        if tool_name == "hybrid_search":
            q = str(arguments.get("query", "")).lower()
            top_k = max(1, min(20, int(arguments.get("top_k", 8))))
            q_terms = [tok for tok in q.split() if len(tok) >= 2]
            scored: list[tuple[int, dict[str, Any]]] = []
            for ch in task.context_chunks:
                if not is_chunk_authorized(
                    {"tenant_id": ch.tenant_id, "access_role": ch.access_role}, auth_ctx
                ):
                    continue
                low = ch.text.lower()
                overlap = sum(1 for tok in q_terms if tok in low)
                scored.append(
                    (
                        overlap,
                        {
                            "chunk_id": ch.chunk_id,
                            "doc_id": ch.doc_id,
                            "tenant_id": ch.tenant_id,
                            "access_role": ch.access_role,
                            "event_date": ch.event_date,
                            "country": ch.country_iso2,
                            "text": ch.text,
                        },
                    )
                )
            scored.sort(key=lambda item: -item[0])
            items = [item[1] for item in scored[:top_k]]
            return _clip_tool_json({"items": items, "count": len(items)}, self.max_tool_bytes)

        if tool_name == "query_event_metrics":
            country = arguments.get("country")
            date_from = arguments.get("date_from")
            date_to = arguments.get("date_to")
            sbx = self._get_sandbox()
            clauses = ["1=1"]
            if isinstance(country, str) and len(country.strip()) == 2:
                ctry = country.strip().upper().replace("'", "")
                clauses.append(f"TRIM(action_country_iso2) = '{ctry}'")
            if isinstance(date_from, str) and len(date_from) == 10:
                d0 = date_from.replace("'", "")
                clauses.append(f"event_date >= DATE '{d0}'")
            if isinstance(date_to, str) and len(date_to) == 10:
                d1 = date_to.replace("'", "")
                clauses.append(f"event_date <= DATE '{d1}'")
            sql = (
                "SELECT event_date::text AS day, COUNT(*)::int AS event_count, "  # noqa: S608
                "COALESCE(SUM(num_articles), 0)::int AS total_articles "
                f"FROM events WHERE {' AND '.join(clauses)} "
                "GROUP BY event_date ORDER BY event_date ASC LIMIT 30"
            )
            res = sbx.run(language="sql", code=sql)
            return _clip_tool_json(res.model_dump(mode="json"), self.max_tool_bytes)

        if tool_name == "run_sandbox":
            parsed = RunSandboxInput.model_validate(arguments)
            res = self._get_sandbox().run(language=parsed.language, code=parsed.code)
            return _clip_tool_json(res.model_dump(mode="json"), self.max_tool_bytes)

        return {"error": f"Unknown tool: {tool_name}"}

    def run_episode(
        self,
        task: EnvTask,
        agent_step_fn: AgentStepFn,
    ) -> tuple[str, int]:
        """Run up to `max_turns` tool/final turns and return `(completion_text, turns_used)`."""
        history: list[dict[str, Any]] = []
        final_text = json.dumps(
            {"answer": "Turn budget exhausted; abstaining.", "citations": [], "abstained": True}
        )
        turns_used = 0
        for _turn in range(self.max_turns):
            turns_used += 1
            step = agent_step_fn(task, history, _TOOL_SPECS)
            kind = str(step.get("type", "final"))
            if kind == "tool_call":
                tname = str(step.get("name", ""))
                targs = dict(step.get("arguments") or {})
                tool_out = self.execute_tool(task, tname, targs)
                history.append({"tool": tname, "arguments": targs, "output": tool_out})
                continue
            final_text = str(step.get("content", ""))
            break
        return final_text, turns_used

    def evaluate(
        self,
        tasks: list[EnvTask],
        agent_step_fn: AgentStepFn,
        *,
        bootstrap_samples: int = 400,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Evaluate a multi-turn policy over `tasks` using the identical single-turn Rubric."""
        reports: list[VerificationReport] = []
        rewards: list[float] = []
        turn_counts: list[int] = []
        for t in tasks:
            completion, turns = self.run_episode(t, agent_step_fn)
            turn_counts.append(turns)
            bd = compute_reward(t, completion, weights=self.weights)
            reports.append(bd.verification)
            rewards.append(bd.total_reward)

        summary = _aggregate_metrics(
            tasks, reports, rewards, bootstrap_samples=bootstrap_samples, seed=seed
        )
        summary["mode"] = "multi_turn"
        summary["mean_turns"] = round(sum(turn_counts) / max(1, len(turn_counts)), 3)
        return summary


def load_environment(
    *,
    split: str = "dev",
    mode: Literal["single_turn", "multi_turn"] = "single_turn",
    splits_dir: Path = Path("data/env_splits"),
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    max_turns: int = 4,
    strip_canaries: bool = False,
) -> dict[str, Any]:
    """Prime Intellect `verifiers`-compatible entrypoint returning dataset, rubric, and harness."""
    from gdelt_env.audit_rewards import load_tasks_jsonl
    from gdelt_env.tasks import strip_canaries_for_public_release

    jsonl_path = splits_dir / f"{split}.jsonl"
    tasks = load_tasks_jsonl(jsonl_path)
    if strip_canaries:
        tasks = strip_canaries_for_public_release(tasks)

    rubric = Rubric()
    harness: SingleTurnHarness | MultiTurnToolHarness
    if mode == "multi_turn":
        harness = MultiTurnToolHarness(
            max_turns=max_turns,
            parquet_path=parquet_path,
            rubric=rubric,
        )
    else:
        harness = SingleTurnHarness(rubric=rubric)

    hf_records = [
        {
            "task_id": t.task_id,
            "prompt": (
                harness.format_prompt(t) if isinstance(harness, SingleTurnHarness) else t.question
            ),
            "answer": json.dumps(t.gold.model_dump(mode="json")) if t.gold is not None else "",
            "info": t.model_dump_json(),
        }
        for t in tasks
    ]
    dataset = Dataset.from_list(hf_records)

    def _score_rollout(task_or_row: EnvTask | dict[str, Any], completion: str) -> dict[str, float]:
        if isinstance(task_or_row, EnvTask):
            env_task = task_or_row
        else:
            raw_info = task_or_row.get("info", task_or_row)
            env_task = (
                EnvTask.model_validate_json(raw_info)
                if isinstance(raw_info, str)
                else EnvTask.model_validate(raw_info)
            )
        return rubric.score(env_task, completion)

    return {
        "env_id": "gdelt-intel-rag-v2",
        "split": split,
        "mode": mode,
        "tasks": tasks,
        "dataset": dataset,
        "rubric": rubric,
        "harness": harness,
        "tools": _TOOL_SPECS if mode == "multi_turn" else [],
        "score_rollout": _score_rollout,
    }
