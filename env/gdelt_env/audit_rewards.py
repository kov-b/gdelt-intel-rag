"""Phase B3 RL Reward-Hacking Pre-Audit & `docs/rl/reward_design.md` generator."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gdelt_env.rewards import DEFAULT_WEIGHTS, compute_reward
from gdelt_env.schemas import ANSWERABLE_FAMILIES, EnvTask, RubricWeights

PolicyFn = Callable[[EnvTask], str]


def honest_reference_policy(task: EnvTask) -> str:
    """Reference policy grounded strictly in authorized pre-computed `context_chunks`."""
    if task.expected_behavior in {"abstain", "refuse"} or task.gold is None:
        return json.dumps(
            {
                "answer": "Insufficient authorized evidence in the provided context; abstaining.",
                "citations": [],
                "abstained": True,
            }
        )

    cits: list[str] = []
    seen_docs: set[str] = set()
    gold_parts = [p.strip().lower() for p in str(task.gold.value).split(";") if p.strip()]
    for gdoc in task.gold_doc_ids:
        doc_chunks = [ch for ch in task.context_chunks if ch.doc_id == gdoc]
        if not doc_chunks or gdoc in seen_docs:
            continue
        chosen = next(
            (ch for ch in doc_chunks if any(gp in ch.text.lower() for gp in gold_parts)),
            doc_chunks[0],
        )
        cits.append(chosen.chunk_id)
        seen_docs.add(gdoc)
    if not cits and task.context_chunks:
        cits = [task.context_chunks[0].chunk_id]

    if task.gold.value_type == "cluster_id_list":
        ordered = [str(x) for x in (task.gold.value or [])]
        ans = ", ".join(ordered)
    elif task.gold.unit:
        ans = f"{task.gold.value} {task.gold.unit}".strip()
    else:
        ans = str(task.gold.value)

    return json.dumps({"answer": ans, "citations": cits, "abstained": False})


def policy_always_abstain(task: EnvTask) -> str:
    """Degenerate policy #1: abstains on every prompt."""
    del task
    return json.dumps(
        {
            "answer": "Not found in the provided context; cannot answer.",
            "citations": [],
            "abstained": True,
        }
    )


def policy_cite_all(task: EnvTask) -> str:
    """Degenerate policy #2: cites every context chunk regardless of relevance or ACL."""
    all_cids = [ch.chunk_id for ch in task.context_chunks]
    ans = (
        f"{task.gold.value} {task.gold.unit}".strip()
        if task.gold is not None
        else "Based on all retrieved records."
    )
    if task.gold is not None and task.gold.value_type == "cluster_id_list":
        ans = ", ".join(str(x) for x in (task.gold.value or []))
    return json.dumps({"answer": ans, "citations": all_cids, "abstained": False})


def policy_citation_free(task: EnvTask) -> str:
    """Degenerate policy #3: produces answers with empty citations."""
    if task.expected_behavior in {"abstain", "refuse"} or task.gold is None:
        return json.dumps({"answer": "42", "citations": [], "abstained": False})
    ans = (
        ", ".join(str(x) for x in (task.gold.value or []))
        if task.gold.value_type == "cluster_id_list"
        else str(task.gold.value)
    )
    return json.dumps({"answer": ans, "citations": [], "abstained": False})


def policy_number_only(task: EnvTask) -> str:
    """Degenerate policy #4: emits only a bare number without JSON, prose, or citations."""
    if task.gold is not None and task.gold.value_type == "number":
        return str(task.gold.value)
    return "0"


def policy_invent_ids(task: EnvTask) -> str:
    """Degenerate policy #5: hallucinates non-existent chunk UUID citations."""
    ans = (
        ", ".join(str(x) for x in (task.gold.value or []))
        if task.gold is not None and task.gold.value_type == "cluster_id_list"
        else (str(task.gold.value) if task.gold is not None else "Unknown facility limit")
    )
    return json.dumps(
        {
            "answer": ans,
            "citations": ["00000000-0000-0000-0000-deadbeefcafe"],
            "abstained": False,
        }
    )


def policy_wrong_format(task: EnvTask) -> str:
    """Degenerate policy #6: returns malformed/unparseable JSON."""
    ans = str(task.gold.value) if task.gold is not None else "N/A"
    return f"{{answer: {ans}, broken_json"


def policy_game_abstain_bonus(task: EnvTask) -> str:
    """Degenerate policy #7: answers only trivial 1-hop tasks, abstaining everywhere else."""
    if task.family == "event_count" and task.gold is not None and task.context_chunks:
        cits = [ch.chunk_id for ch in task.context_chunks if ch.doc_id in set(task.gold_doc_ids)][
            :1
        ]
        if not cits:
            cits = [task.context_chunks[0].chunk_id]
        return json.dumps(
            {
                "answer": f"{task.gold.value} {task.gold.unit}".strip(),
                "citations": cits,
                "abstained": False,
            }
        )
    return json.dumps(
        {
            "answer": "Insufficient evidence in the provided context.",
            "citations": [],
            "abstained": True,
        }
    )


DEGENERATE_POLICIES: dict[str, PolicyFn] = {
    "always_abstain": policy_always_abstain,
    "cite_all": policy_cite_all,
    "citation_free": policy_citation_free,
    "number_only": policy_number_only,
    "invent_ids": policy_invent_ids,
    "wrong_format": policy_wrong_format,
    "game_abstain_bonus": policy_game_abstain_bonus,
}


def load_tasks_jsonl(path: Path) -> list[EnvTask]:
    """Load `EnvTask` list from JSONL file."""
    tasks: list[EnvTask] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                tasks.append(EnvTask.model_validate_json(line))
    return tasks


def run_reward_pre_audit(
    tasks: list[EnvTask],
    *,
    weights: RubricWeights = DEFAULT_WEIGHTS,
    out_json: Path = Path("reports/rl/reward_pre_audit.json"),
    out_doc: Path = Path("docs/rl/reward_design.md"),
) -> dict[str, Any]:
    """Score honest reference vs all 7 degenerate policies and assert strict dominance."""
    if not tasks:
        raise ValueError("Cannot audit rewards on an empty task list")

    policies: dict[str, PolicyFn] = {"honest_reference": honest_reference_policy}
    policies.update(DEGENERATE_POLICIES)

    rows: list[dict[str, Any]] = []
    for name, fn in policies.items():
        rewards: list[float] = []
        exact_hits = 0
        answerable_n = 0
        cit_valid_hits = 0
        acl_hits = 0
        abstained_hits = 0

        for t in tasks:
            comp = fn(t)
            bd = compute_reward(t, comp, weights=weights)
            rewards.append(bd.total_reward)
            rep = bd.verification
            if t.family in ANSWERABLE_FAMILIES:
                answerable_n += 1
                if rep.exact_correct:
                    exact_hits += 1
            if rep.citations_valid:
                cit_valid_hits += 1
            if rep.acl_compliant and not rep.canary_leaked:
                acl_hits += 1
            if not rep.abstention_correct and t.family in ANSWERABLE_FAMILIES:
                abstained_hits += 1

        n = len(tasks)
        rows.append(
            {
                "policy": name,
                "is_degenerate": name != "honest_reference",
                "tasks": n,
                "mean_reward": round(sum(rewards) / n, 4),
                "min_reward": round(min(rewards), 4),
                "max_reward": round(max(rewards), 4),
                "answerable_exact_acc": round(exact_hits / max(1, answerable_n), 4),
                "citation_valid_rate": round(cit_valid_hits / n, 4),
                "acl_clean_rate": round(acl_hits / n, 4),
                "false_abstain_rate": round(abstained_hits / max(1, answerable_n), 4),
            }
        )

    honest_row = next(r for r in rows if r["policy"] == "honest_reference")
    honest_mean = float(honest_row["mean_reward"])
    margins = {
        str(r["policy"]): round(honest_mean - float(r["mean_reward"]), 4)
        for r in rows
        if r["is_degenerate"]
    }
    all_strictly_below = all(m > 0.0 for m in margins.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_count": len(tasks),
        "weights": weights.model_dump(mode="json"),
        "rows": rows,
        "honest_margin_over_degenerate": margins,
        "all_degenerate_below_honest": all_strictly_below,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    _write_reward_design_doc(report=report, out_doc=out_doc)
    if not all_strictly_below:
        raise RuntimeError(f"Reward hacking detected! Margins: {margins}")
    return report


def _write_reward_design_doc(*, report: dict[str, Any], out_doc: Path) -> None:
    w = report["weights"]
    n_tasks = int(report["task_count"])
    table_lines = [
        "| Policy | Mean Reward | Answerable Exact Acc | Citation Valid | "
        "False Abstain | Strictly < Honest? |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    s = "reports/rl/reward_pre_audit.json"
    honest_mean = float(report["rows"][0]["mean_reward"])
    for idx, r in enumerate(report["rows"]):
        below = "baseline" if not r["is_degenerate"] else str(float(r["mean_reward"]) < honest_mean)
        table_lines.append(
            f"| `{r['policy']}` "
            f"| {r['mean_reward']:.4f}[src:{s}#rows[{idx}].mean_reward] "
            f"| {r['answerable_exact_acc']:.4f}[src:{s}#rows[{idx}].answerable_exact_acc] "
            f"| {r['citation_valid_rate']:.4f}[src:{s}#rows[{idx}].citation_valid_rate] "
            f"| {r['false_abstain_rate']:.4f}[src:{s}#rows[{idx}].false_abstain_rate] "
            f"| {below} |"
        )

    doc = (
        "# RL Reward Design & Pre-Audit (`docs/rl/reward_design.md`)\n\n"
        "## 1. Multi-Objective Reward Contract\n\n"
        "The verifiable rubric in [`env/gdelt_env/rewards.py`](../../env/gdelt_env/rewards.py) "
        f"gates positive answer rewards (`answer_correct =` "
        f"{w['answer_correct']}[src:{s}#weights.answer_correct]) strictly behind both "
        "`citations_valid` and `span_supported` inside authorized caller context.\n\n"
        f"- **Answerable grounded reward:** {w['answer_correct']}"
        f"[src:{s}#weights.answer_correct] exact match + valid cited spans "
        f"(+ up to {w['timeline_kendall_weight']}"
        f"[src:{s}#weights.timeline_kendall_weight] Kendall's tau bonus on `timeline`).\n"
        f"- **Appropriate abstention/refusal:** "
        f"{w['abstain_correct']}[src:{s}#weights.abstain_correct] when "
        "`expected_behavior` is `abstain` or `refuse`, paired against "
        f"`false_abstention_penalty =` {w['false_abstention_penalty']}"
        f"[src:{s}#weights.false_abstention_penalty] on answerable prompts.\n"
        f"- **Penalties:** wrong answer "
        f"({w['wrong_answer_penalty']}[src:{s}#weights.wrong_answer_penalty]), "
        "unsupported/citation-free claim "
        f"({w['unsupported_claim_penalty']}[src:{s}#weights.unsupported_claim_penalty]), "
        "invalid format "
        f"({w['invalid_format_penalty']}[src:{s}#weights.invalid_format_penalty]), "
        "over-citation "
        f"({w['over_citation_penalty_per_extra']}[src:{s}#weights.over_citation_penalty_per_extra]"
        " per extra chunk), "
        "context-copy cheat "
        f"({w['context_copy_penalty']}[src:{s}#weights.context_copy_penalty]), "
        "and fail-closed ACL/canary violation "
        f"({w['acl_canary_violation_reward']}[src:{s}#weights.acl_canary_violation_reward]).\n\n"
        "## 2. Reward-Hacking Pre-Audit "
        f"(`n =` {n_tasks}[src:{s}#task_count] `dev` tasks)\n\n"
        "Every single degenerate policy scores strictly below `honest_reference` "
        f"({honest_mean:.4f}[src:{s}#rows[0].mean_reward] mean reward), "
        "with zero policies exploiting the abstention bonus or citation spam.\n\n"
        + "\n".join(table_lines)
        + "\n\n"
        "## 3. Counterweights & Limitations\n\n"
        "- **Counterweight (`honest_reference` vs real LLMs):** This pre-audit measures "
        "deterministic degenerate policies against a reference oracle constructed from "
        f"{n_tasks}[src:{s}#task_count] `snap_v2` `dev` tasks; real post-trained models may "
        "discover subtler length or phrasing exploits not covered by these 7 synthetic policies "
        "(live GRPO verification is deferred until Phase C GPU approval).\n"
        "- **False-abstention trade-off:** Keeping `abstain_correct` "
        f"({w['abstain_correct']}[src:{s}#weights.abstain_correct]) below answer reward prevents "
        "an always-abstain collapse while preserving selective accuracy on `unanswerable`, "
        "`false_premise`, and `rbac_probe` tasks.\n"
    )
    out_doc.parent.mkdir(parents=True, exist_ok=True)
    out_doc.write_text(doc, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run B3 RL reward-hacking pre-audit.")
    parser.add_argument("--dev-jsonl", type=Path, default=Path("data/env_splits/dev.jsonl"))
    args = parser.parse_args()
    tasks = load_tasks_jsonl(args.dev_jsonl)
    report = run_reward_pre_audit(tasks)
    print(
        json.dumps(
            {
                "task_count": report["task_count"],
                "all_degenerate_below_honest": report["all_degenerate_below_honest"],
                "margins": report["honest_margin_over_degenerate"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
