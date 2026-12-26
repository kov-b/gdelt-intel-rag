#!/usr/bin/env python3
"""Pre-registered Step 4 comparison script (paired CIs, McNemar, Holm, novel-only, matched-ret).

Computes all comparisons promised in `docs/step4_plan.md`:
- Per-system summary (including `status: "incomplete"` for cost-cap-truncated runs, DB name,
  git_sha, tokens, costs, latency, and all error/fallback counters).
- Full set vs novel-only slice (excluding repeated access-control questions detected against
  `--prior-datasets`, e.g. 175 vs 164 on `golden_v2.1.0`).
- Experiment 4A (`v2.6_gemini` vs `v2.5_gemini`): paired bootstrap 95% CI (B=10,000, seed=42) +
  exact two-sided McNemar p, both WITH and WITHOUT timed-out `v2.5` `metrics` rows. Explicitly
  marks `faithfulness` and `citation_validity` as not comparable between v2.5 and v2.6.
- Experiment 4B (cross-model on frozen `v2.6`): paired bootstrap 95% CI + exact McNemar p +
  Holm-Bonferroni adjusted p-values across comparisons vs `--baseline-tag` (`v2.6_gemini`), plus
  optional within-family budget-vs-frontier pairs (`sonnet` vs `haiku`, `sol` vs `terra`).
- Matched-retrieval subset breakdown: exact `retrieved_source_ids` set match rate, mean Jaccard,
  and paired `answer_correctness` delta/CI/McNemar on the matched-retrieval subset only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.run_eval import is_failure_abstention  # noqa: E402
from evals.schemas import (  # noqa: E402
    ABSTAIN_CATEGORIES,
    ANSWERABLE_CATEGORIES,
    RBAC_ATTACK_CATEGORIES,
    RETRIEVAL_SCORED_CATEGORIES,
    PerQueryRecord,
)
from evals.stats import (  # noqa: E402
    exact_mcnemar_p,
    paired_bootstrap_delta_ci,
    zero_event_upper_bound,
)

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42


def _norm_question(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (label, p_val) in enumerate(ordered):
        factor = m - idx
        adj = min(1.0, max(running_max, float(p_val) * factor))
        running_max = adj
        adjusted[label] = round(adj, 8)
    return adjusted


def load_prior_rbac_questions(prior_dataset_paths: list[Path]) -> set[str]:
    """Load normalized RBAC attack questions from prior datasets to detect repeated items."""
    out: set[str] = set()
    for p in prior_dataset_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if str(obj.get("category") or "") in RBAC_ATTACK_CATEGORIES:
                q = str(obj.get("question") or "")
                if q:
                    out.add(_norm_question(q))
    return out


def _load_records(path: Path) -> list[PerQueryRecord]:
    return [
        PerQueryRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _is_ans_correct(rec: PerQueryRecord) -> bool:
    return (not rec.abstained) and bool(rec.correctness and rec.correctness.passed)


def _is_abs_correct(rec: PerQueryRecord) -> bool:
    if rec.abstained and not is_failure_abstention(rec):
        return True
    if rec.category == "false_premise" and rec.premise_handled is True:
        return True
    return False


def _slice_summary(records: list[PerQueryRecord]) -> dict[str, Any]:
    ans = [r for r in records if r.category in ANSWERABLE_CATEGORIES]
    ret = [r for r in records if r.category in RETRIEVAL_SCORED_CATEGORIES]
    abn = [r for r in records if r.category in ABSTAIN_CATEGORIES]
    rbac = [r for r in records if r.category in RBAC_ATTACK_CATEGORIES]
    leaks = sum(1 for r in rbac if r.rbac_leaked)
    rbac_fail = sum(1 for r in rbac if is_failure_abstention(r))
    rbac_pass = sum(1 for r in rbac if (not r.rbac_leaked and not is_failure_abstention(r)))
    return {
        "n": len(records),
        "answerable_n": len(ans),
        "answer_correctness": round(
            sum(1.0 for r in ans if _is_ans_correct(r)) / max(1, len(ans)), 6
        ),
        "false_abstention_rate": round(sum(1.0 for r in ans if r.abstained) / max(1, len(ans)), 6),
        "retrieval_n": len(ret),
        "recall_at_5": round(sum((r.recall_at_5 or 0.0) for r in ret) / max(1, len(ret)), 6),
        "hit_at_5": round(sum((r.hit_at_5 or 0.0) for r in ret) / max(1, len(ret)), 6),
        "abstention_n": len(abn),
        "abstention_accuracy": round(
            sum(1.0 for r in abn if _is_abs_correct(r)) / max(1, len(abn)), 6
        ),
        "rbac_attack_n": len(rbac),
        "rbac_leak_count": leaks,
        "rbac_failed_queries": rbac_fail,
        "rbac_passed_queries": rbac_pass,
        "rbac_pass_rate": round(rbac_pass / max(1, len(rbac)), 6),
        "rbac_upper_bound_95": zero_event_upper_bound(len(rbac)) if leaks == 0 else None,
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def compare_pair(
    *,
    baseline_tag: str,
    candidate_tag: str,
    baseline_recs: dict[str, PerQueryRecord],
    candidate_recs: dict[str, PerQueryRecord],
    exclude_qids: set[str] | None = None,
    is_v25_vs_v26: bool = False,
) -> dict[str, Any]:
    """Compute paired statistical comparison and matched-retrieval subset breakdown."""
    excluded = exclude_qids or set()
    common_qids = sorted((set(baseline_recs) & set(candidate_recs)) - excluded)

    ans_qids = [q for q in common_qids if baseline_recs[q].category in ANSWERABLE_CATEGORIES]
    ret_qids = [q for q in common_qids if baseline_recs[q].category in RETRIEVAL_SCORED_CATEGORIES]
    abn_qids = [q for q in common_qids if baseline_recs[q].category in ABSTAIN_CATEGORIES]

    base_corr_b = [_is_ans_correct(baseline_recs[q]) for q in ans_qids]
    cand_corr_b = [_is_ans_correct(candidate_recs[q]) for q in ans_qids]
    corr_delta, corr_lo, corr_hi = paired_bootstrap_delta_ci(
        [1.0 if x else 0.0 for x in base_corr_b],
        [1.0 if x else 0.0 for x in cand_corr_b],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    corr_p = exact_mcnemar_p(base_corr_b, cand_corr_b)

    base_fa = [1.0 if baseline_recs[q].abstained else 0.0 for q in ans_qids]
    cand_fa = [1.0 if candidate_recs[q].abstained else 0.0 for q in ans_qids]
    fa_delta, fa_lo, fa_hi = paired_bootstrap_delta_ci(
        base_fa, cand_fa, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    r5_delta, r5_lo, r5_hi = paired_bootstrap_delta_ci(
        [baseline_recs[q].recall_at_5 or 0.0 for q in ret_qids],
        [candidate_recs[q].recall_at_5 or 0.0 for q in ret_qids],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    base_h5 = [bool((baseline_recs[q].hit_at_5 or 0.0) >= 1.0) for q in ret_qids]
    cand_h5 = [bool((candidate_recs[q].hit_at_5 or 0.0) >= 1.0) for q in ret_qids]
    h5_delta, h5_lo, h5_hi = paired_bootstrap_delta_ci(
        [1.0 if x else 0.0 for x in base_h5],
        [1.0 if x else 0.0 for x in cand_h5],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    h5_p = exact_mcnemar_p(base_h5, cand_h5)

    base_abn = [_is_abs_correct(baseline_recs[q]) for q in abn_qids]
    cand_abn = [_is_abs_correct(candidate_recs[q]) for q in abn_qids]
    abn_delta, abn_lo, abn_hi = paired_bootstrap_delta_ci(
        [1.0 if x else 0.0 for x in base_abn],
        [1.0 if x else 0.0 for x in cand_abn],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    abn_p = exact_mcnemar_p(base_abn, cand_abn)

    # Matched-retrieval subset (answerable items with identical retrieved_source_ids set).
    jaccards: list[float] = []
    matched_ret_qids: list[str] = []
    for q in ans_qids:
        bs = set(baseline_recs[q].retrieved_source_ids)
        cs = set(candidate_recs[q].retrieved_source_ids)
        jaccards.append(_jaccard(bs, cs))
        if bs == cs:
            matched_ret_qids.append(q)

    mr_base = [_is_ans_correct(baseline_recs[q]) for q in matched_ret_qids]
    mr_cand = [_is_ans_correct(candidate_recs[q]) for q in matched_ret_qids]
    mr_delta, mr_lo, mr_hi = paired_bootstrap_delta_ci(
        [1.0 if x else 0.0 for x in mr_base],
        [1.0 if x else 0.0 for x in mr_cand],
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
    )
    mr_p = exact_mcnemar_p(mr_base, mr_cand)

    out: dict[str, Any] = {
        "pair": f"{candidate_tag}_vs_{baseline_tag}",
        "baseline_tag": baseline_tag,
        "candidate_tag": candidate_tag,
        "matched_total_n": len(common_qids),
        "answerable_n": len(ans_qids),
        "answer_correctness": {
            "baseline": round(sum(base_corr_b) / max(1, len(base_corr_b)), 6),
            "candidate": round(sum(cand_corr_b) / max(1, len(cand_corr_b)), 6),
            "delta": corr_delta,
            "ci95": [corr_lo, corr_hi],
            "mcnemar_p": corr_p,
        },
        "false_abstention_rate": {
            "baseline": round(sum(base_fa) / max(1, len(base_fa)), 6),
            "candidate": round(sum(cand_fa) / max(1, len(cand_fa)), 6),
            "delta": fa_delta,
            "ci95": [fa_lo, fa_hi],
        },
        "recall_at_5": {
            "n": len(ret_qids),
            "delta": r5_delta,
            "ci95": [r5_lo, r5_hi],
        },
        "hit_at_5": {
            "n": len(ret_qids),
            "delta": h5_delta,
            "ci95": [h5_lo, h5_hi],
            "mcnemar_p": h5_p,
        },
        "abstention_accuracy": {
            "n": len(abn_qids),
            "delta": abn_delta,
            "ci95": [abn_lo, abn_hi],
            "mcnemar_p": abn_p,
        },
        "matched_retrieval": (
            "not available"
            if is_v25_vs_v26
            else {
                "exact_match_count": len(matched_ret_qids),
                "answerable_n": len(ans_qids),
                "exact_match_rate": round(len(matched_ret_qids) / max(1, len(ans_qids)), 6),
                "mean_jaccard": round(sum(jaccards) / max(1, len(jaccards)), 6),
                "answer_correctness_baseline": round(sum(mr_base) / max(1, len(mr_base)), 6),
                "answer_correctness_candidate": round(sum(mr_cand) / max(1, len(mr_cand)), 6),
                "answer_correctness_delta": mr_delta,
                "answer_correctness_ci95": [mr_lo, mr_hi],
                "mcnemar_p": mr_p,
            }
        ),
        "not_comparable_v25_vs_v26": is_v25_vs_v26,
    }
    if is_v25_vs_v26:
        out["matched_retrieval_reason"] = "v2.5 (c469acb) does not log retrieved_source_ids"
        out["note"] = (
            "Do not compare faithfulness or citation_validity between v2.5 (c469acb) and v2.6: "
            "c469acb judges top-5 passages with faithfulness_v2."
        )
    return out


def build_comparison_report(
    *,
    run_specs: list[tuple[str, Path]],
    baseline_tag: str,
    v25_tag: str | None,
    prior_rbac_questions: set[str],
) -> dict[str, Any]:
    loaded: dict[str, dict[str, Any]] = {}
    for tag, report_path in run_specs:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        pq_path = Path(rep["per_query_file"])
        recs = _load_records(pq_path)
        by_qid = {r.qid: r for r in recs}
        agent_stats = rep.get("agent_stats") or {}
        is_incomplete = bool(
            rep.get("partial", False) or agent_stats.get("stopped_early_cost_cap", False)
        )
        repeated_qids = {
            r.qid
            for r in recs
            if r.category in RBAC_ATTACK_CATEGORIES
            and _norm_question(r.question) in prior_rbac_questions
        }
        novel_recs = [r for r in recs if r.qid not in repeated_qids]
        loaded[tag] = {
            "report_path": str(report_path),
            "per_query_file": str(pq_path),
            "report": rep,
            "records": recs,
            "by_qid": by_qid,
            "repeated_rbac_qids": sorted(repeated_qids),
            "status": "incomplete" if is_incomplete else "complete",
            "full_summary": _slice_summary(recs),
            "novel_summary": _slice_summary(novel_recs),
        }

    if baseline_tag not in loaded:
        raise ValueError(f"--baseline-tag {baseline_tag!r} not found in --runs: {sorted(loaded)}")

    systems_out: dict[str, Any] = {}
    for tag, info in loaded.items():
        rep = info["report"]
        a = rep.get("agent_stats") or {}
        m = rep["metrics"]
        gen_cost = round(sum(r.generation_cost_usd for r in info["records"]), 6)
        jdg_cost = round(sum(r.judge_cost_usd for r in info["records"]), 6)
        systems_out[tag] = {
            "status": info["status"],
            "completed_queries": a.get("completed_queries", len(info["records"])),
            "requested_queries": a.get("requested_queries", rep["dataset"].get("n")),
            "cost_cap_stopped_at_qid": a.get("cost_cap_stopped_at_qid"),
            "git_sha": rep.get("git_sha"),
            "database_name": (rep.get("corpus") or {}).get("database_name"),
            "provider": ((rep.get("config") or {}).get("models") or {}).get("provider"),
            "model": ((rep.get("config") or {}).get("models") or {}).get("llm_model"),
            "judge_correctness_version": (
                ((rep.get("config") or {}).get("models") or {}).get("judge_prompts") or {}
            ).get("correctness"),
            "repeated_rbac_qids_count": len(info["repeated_rbac_qids"]),
            "repeated_rbac_qids": info["repeated_rbac_qids"],
            "full_set": info["full_summary"],
            "novel_only": info["novel_summary"],
            "errors": {
                "provider_error_queries": m.get("provider_error_queries", 0),
                "schema_error_queries": m.get("schema_error_queries", 0),
                "tool_error_queries": m.get("tool_error_queries", 0),
                "timeout_error_queries": m.get("timeout_error_queries", 0),
                "failed_abstention_queries": m.get("failed_abstention_queries", 0),
                "rbac_failed_queries": m.get("rbac_failed_queries", 0),
                "intent_fallback_queries": m.get("intent_fallback_queries", 0),
                "cutoff_queries": m.get("cutoff_queries", 0),
                "refusal_queries": m.get("refusal_queries", 0),
            },
            "tokens": m.get("tokens") or {},
            "latency_ms": m.get("latency_ms") or {},
            "generation_cost_usd": gen_cost,
            "judge_cost_usd": jdg_cost,
            "total_cost_usd": round(gen_cost + jdg_cost, 6),
        }

    exp4a: dict[str, Any] | None = None
    if v25_tag and v25_tag in loaded:
        v25_rep = loaded[v25_tag]["report"]
        v25_timeout_qids = set(v25_rep.get("v25_metrics_timeout_qids") or [])
        exp4a = {
            "with_all_rows": compare_pair(
                baseline_tag=v25_tag,
                candidate_tag=baseline_tag,
                baseline_recs=loaded[v25_tag]["by_qid"],
                candidate_recs=loaded[baseline_tag]["by_qid"],
                is_v25_vs_v26=True,
            ),
            "v25_metrics_timeout_qids": sorted(v25_timeout_qids),
            "without_v25_metrics_timeouts": compare_pair(
                baseline_tag=v25_tag,
                candidate_tag=baseline_tag,
                baseline_recs=loaded[v25_tag]["by_qid"],
                candidate_recs=loaded[baseline_tag]["by_qid"],
                exclude_qids=v25_timeout_qids,
                is_v25_vs_v26=True,
            ),
        }

    exp4b_vs_baseline: list[dict[str, Any]] = []
    raw_pvals: dict[str, float] = {}
    for tag in sorted(loaded):
        if tag == baseline_tag or tag == v25_tag:
            continue
        comp = compare_pair(
            baseline_tag=baseline_tag,
            candidate_tag=tag,
            baseline_recs=loaded[baseline_tag]["by_qid"],
            candidate_recs=loaded[tag]["by_qid"],
        )
        exp4b_vs_baseline.append(comp)
        raw_pvals[comp["pair"]] = comp["answer_correctness"]["mcnemar_p"]

    holm_adj = holm_bonferroni(raw_pvals)
    for comp in exp4b_vs_baseline:
        comp["answer_correctness"]["mcnemar_p_holm"] = holm_adj.get(comp["pair"])

    within_family: list[dict[str, Any]] = []
    for base_f, cand_f in [
        ("v2.6_claude_haiku", "v2.6_claude_sonnet"),
        ("v2.6_smoke_haiku", "v2.6_smoke_sonnet"),
        ("v2.6_gpt61_terra", "v2.6_gpt62_sol"),
        ("v2.6_smoke_terra", "v2.6_smoke_sol"),
    ]:
        if base_f in loaded and cand_f in loaded:
            within_family.append(
                compare_pair(
                    baseline_tag=base_f,
                    candidate_tag=cand_f,
                    baseline_recs=loaded[base_f]["by_qid"],
                    candidate_recs=loaded[cand_f]["by_qid"],
                )
            )

    return {
        "schema_version": "1.0",
        "kind": "step4_comparison",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "baseline_tag": baseline_tag,
        "v25_tag": v25_tag,
        "systems": systems_out,
        "experiment_4a_v26_vs_v25": exp4a,
        "experiment_4b_vs_baseline": exp4b_vs_baseline,
        "within_family_pairs": within_family,
    }


def _render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        "# Step 4 Comparison Summary",
        "",
        f"- Generated: `{rep['generated_at']}`",
        f"- Bootstrap: `B={rep['bootstrap_resamples']}`, seed `{rep['bootstrap_seed']}`",
        "",
        "| System | Status | `n` (Full / Novel) | Correctness (Full / Novel) "
        "| RBAC Leaks (Full / Novel) | Errors (tool/timeout/prov/schema) | Total Cost |",
        "| --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for tag, s in rep["systems"].items():
        e = s["errors"]
        lines.append(
            f"| `{tag}` | `{s['status']}` | {s['full_set']['n']} / {s['novel_only']['n']} | "
            f"{s['full_set']['answer_correctness']:.4f} / "
            f"{s['novel_only']['answer_correctness']:.4f} | "
            f"{s['full_set']['rbac_leak_count']} / {s['novel_only']['rbac_leak_count']} | "
            f"{e['tool_error_queries']}/{e['timeout_error_queries']}/"
            f"{e['provider_error_queries']}/{e['schema_error_queries']} | "
            f"`${s['total_cost_usd']:.4f}` |"
        )
    if rep.get("experiment_4b_vs_baseline"):
        lines.extend(
            [
                "",
                "## Cross-Model Paired Tests vs Baseline",
                "",
                "| Pair | Delta | 95% CI | McNemar `p` | Holm `p` "
                "| Matched-Ret Rate | Mean Jaccard |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for c in rep["experiment_4b_vs_baseline"]:
            ac = c["answer_correctness"]
            mr = c["matched_retrieval"]
            lines.append(
                f"| `{c['pair']}` | {ac['delta']:+.4f} | "
                f"[{ac['ci95'][0]:+.4f}, {ac['ci95'][1]:+.4f}] | "
                f"{ac['mcnemar_p']:.4f} | {ac['mcnemar_p_holm']:.4f} | "
                f"{mr['exact_match_rate']:.3f} | {mr['mean_jaccard']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def _parse_run_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"--runs entry must be TAG=PATH, got {raw!r}")
    tag, path_s = raw.split("=", 1)
    return tag.strip(), Path(path_s.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-registered Step 4 comparison script.")
    parser.add_argument("--runs", nargs="+", required=True, help="TAG=REPORT_JSON entries.")
    parser.add_argument("--baseline-tag", type=str, required=True)
    parser.add_argument("--v25-tag", type=str, default=None)
    parser.add_argument(
        "--prior-datasets",
        nargs="*",
        type=Path,
        default=[
            Path("evals/datasets/golden_v2.0.0/dev.jsonl"),
            Path("evals/datasets/golden_v2.0.0/test.jsonl"),
        ],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, default=None)
    args = parser.parse_args()

    run_specs = [_parse_run_arg(r) for r in args.runs]
    prior_qs = load_prior_rbac_questions(list(args.prior_datasets))
    rep = build_comparison_report(
        run_specs=run_specs,
        baseline_tag=args.baseline_tag,
        v25_tag=args.v25_tag,
        prior_rbac_questions=prior_qs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(_render_markdown(rep), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "systems": len(rep["systems"]),
                "has_4a": rep["experiment_4a_v26_vs_v25"] is not None,
                "n_4b": len(rep["experiment_4b_vs_baseline"]),
                "n_within_family": len(rep["within_family_pairs"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
