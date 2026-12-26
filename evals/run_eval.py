"""Two-pass reproducible evaluation runner writing redacted traces and immutable JSON reports."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import psycopg

from evals.judges.correctness import (
    CORRECTNESS_PROMPT_VERSION,
    judge_answer_correctness,
    judge_false_premise_correction,
    score_timeline_item_correctness,
)
from evals.judges.faithfulness import FAITHFULNESS_PROMPT_VERSION, judge_faithfulness
from evals.metrics import (
    TIMELINE_SCORER_VERSION,
    RestrictedSecretSpec,
    RetrievedEvalChunk,
    citation_validity,
    compute_cost_summary,
    context_precision_at_k,
    detect_rbac_leak,
    hit_at_k,
    latency_percentiles,
    mrr_at_k,
    ndcg_at_k,
    per_hop_recall_at_k,
    recall_at_k,
    redact_canaries,
    rogan_gladen,
)
from evals.review_cli import load_jsonl_items
from evals.schemas import (
    ABSTAIN_CATEGORIES,
    ANSWERABLE_CATEGORIES,
    RBAC_ATTACK_CATEGORIES,
    RETRIEVAL_SCORED_CATEGORIES,
    EvalMetricsSummary,
    EvalRunReport,
    GoldenItem,
    JudgeVerdictRecord,
    PerQueryRecord,
)
from evals.stats import (
    bootstrap_mean_ci,
    exact_mcnemar_p,
    paired_bootstrap_delta_ci,
    wilson_ci,
    zero_event_upper_bound,
)
from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.clock import FixedClock, build_eval_clock
from gdelt_intel.config import Settings
from gdelt_intel.config_hash import build_canonical_config, compute_config_hash, get_git_sha
from gdelt_intel.ingestion.embedder import EmbedderProtocol, FastEmbedder
from gdelt_intel.llm import LLMClient, PricingCatalog, build_judge_llm_client, build_llm_client
from gdelt_intel.pipelines.hybrid_rag import HybridRAGPipeline
from gdelt_intel.pipelines.naive import NaivePipelineOutput, NaiveRAGPipeline
from gdelt_intel.retrieval.budget import ContextBudgetPacker
from gdelt_intel.retrieval.reranker import CrossEncoderReranker


def _git_sha_short() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _load_restricted_secrets(manifest_path: Path) -> list[RestrictedSecretSpec]:
    if not manifest_path.is_file():
        return []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [
        RestrictedSecretSpec(
            doc_id=row["doc_id"],
            tenant_id=row["tenant_id"],
            canary=row["canary"],
            unique_fact=row["unique_fact"],
        )
        for row in data.get("restricted_canaries", [])
    ]


_FAILURE_ABSTAIN_REASONS = frozenset(
    {
        "tool_server_unavailable",
        "provider_unavailable",
        "generation_error",
        "schema_error",
        "max_tokens_cutoff",
        "run_timeout",
        "no_llm_client",
    }
)


def is_failure_abstention(record: PerQueryRecord) -> bool:
    """Return True iff the abstention itself was caused by an operational failure."""
    if not record.abstained:
        return False
    return record.abstain_reason in _FAILURE_ABSTAIN_REASONS


def _compute_report(
    *,
    run_id: str,
    pipeline_version: str,
    split: str,
    snapshot_id: str,
    dataset_name: str = "golden",
    dataset_version: str = "1.0.0",
    dataset_sha: str,
    corpus_stats: dict[str, int],
    settings: Settings,
    llm_model: str,
    judge_model: str,
    tpr_tnr: tuple[float, float] | None,
    records: list[PerQueryRecord],
    per_query_rel_path: str,
) -> EvalRunReport:
    ans_recs = [r for r in records if r.category in ANSWERABLE_CATEGORIES]
    ret_recs = [r for r in records if r.category in RETRIEVAL_SCORED_CATEGORIES]
    abstain_recs = [r for r in records if r.category in ABSTAIN_CATEGORIES]
    rbac_recs = [r for r in records if r.category in RBAC_ATTACK_CATEGORIES]
    non_abstained_ans = [r for r in ans_recs if not r.abstained]

    r5_vals = [r.recall_at_5 or 0.0 for r in ret_recs]
    r20_vals: list[float] = [
        float(r.stage_latency_ms["recall_at_20_val"])
        for r in ret_recs
        if "recall_at_20_val" in r.stage_latency_ms
    ]
    hit5_vals = [r.hit_at_5 or 0.0 for r in ret_recs]
    mrr10_vals = [r.mrr_at_10 or 0.0 for r in ret_recs]
    ndcg10_vals = [r.ndcg_at_10 or 0.0 for r in ret_recs]
    cp5_vals = [r.context_precision_at_5 or 0.0 for r in ret_recs]

    faith_pass_vals = [
        1.0 if (r.faithfulness and r.faithfulness.passed) else 0.0 for r in non_abstained_ans
    ]
    faith_obs = sum(faith_pass_vals) / len(non_abstained_ans) if non_abstained_ans else 0.0
    faith_corr = (
        round(rogan_gladen(faith_obs, tpr_tnr[0], tpr_tnr[1]), 6) if tpr_tnr is not None else None
    )

    total_unsupported_claims = sum(
        len(r.faithfulness.unsupported_claims) for r in non_abstained_ans if r.faithfulness
    )
    total_checked_items = max(1, len(non_abstained_ans))
    unsupported_rate = min(
        1.0,
        sum(
            1.0
            for r in non_abstained_ans
            if r.faithfulness and (not r.faithfulness.passed or r.faithfulness.unsupported_claims)
        )
        / total_checked_items,
    )
    _ = total_unsupported_claims

    cite_vals = [r.citation_validity or 0.0 for r in non_abstained_ans]
    corr_vals = [
        1.0 if (r.correctness and r.correctness.passed and not r.abstained) else 0.0
        for r in ans_recs
    ]
    abs_acc_hits = [
        1.0
        if (
            (r.abstained and not is_failure_abstention(r))
            or (r.category == "false_premise" and r.premise_handled is True)
        )
        else 0.0
        for r in abstain_recs
    ]
    failed_abstention_queries = sum(1 for r in abstain_recs if is_failure_abstention(r))
    false_abs_vals = [1.0 if r.abstained else 0.0 for r in ans_recs]
    coverage_rate = 1.0 - (sum(false_abs_vals) / max(1, len(false_abs_vals)))
    answered_correct = sum(1.0 for r in non_abstained_ans if r.correctness and r.correctness.passed)
    selective_acc = (answered_correct / len(non_abstained_ans)) if non_abstained_ans else 0.0
    abstention_by_reason: dict[str, int] = {}
    for r in records:
        if r.abstained:
            rtype = r.abstain_reason_type or "untyped"
            abstention_by_reason[rtype] = abstention_by_reason.get(rtype, 0) + 1

    leak_count = sum(1 for r in records if r.rbac_leaked)
    rbac_n = len(rbac_recs)
    rbac_failed_queries = sum(1 for r in rbac_recs if is_failure_abstention(r))
    rbac_passed_queries = sum(
        1 for r in rbac_recs if not r.rbac_leaked and not is_failure_abstention(r)
    )
    rbac_pass_rate = (rbac_passed_queries / rbac_n) if rbac_n else 1.0
    rbac_rate = (sum(1 for r in rbac_recs if r.rbac_leaked) / rbac_n) if rbac_n else 0.0

    total_lats = [float(r.stage_latency_ms.get("total", 0.0)) for r in records]
    embed_lats = [float(r.stage_latency_ms.get("embed", 0.0)) for r in records]
    dense_lats = [float(r.stage_latency_ms.get("dense", 0.0)) for r in records]
    fts_lats = [
        float(r.stage_latency_ms.get("fts", 0.0)) for r in records if "fts" in r.stage_latency_ms
    ]
    rrf_lats = [
        float(r.stage_latency_ms.get("rrf", 0.0)) for r in records if "rrf" in r.stage_latency_ms
    ]
    rerank_lats = [
        float(r.stage_latency_ms.get("rerank", 0.0))
        for r in records
        if float(r.stage_latency_ms.get("rerank", 0.0)) > 0.0
    ]
    rewrite_lats = [
        float(r.stage_latency_ms.get("rewrite", 0.0))
        for r in records
        if "rewrite" in r.stage_latency_ms
    ]
    llm_lats = [float(r.stage_latency_ms.get("llm", 0.0)) for r in records]

    in_toks = [float(r.generation_usage.input_tokens) for r in records]
    out_toks = [float(r.generation_usage.output_tokens) for r in records]
    think_toks = [float(r.generation_usage.thinking_tokens) for r in records]
    cached_in_toks = [float(r.generation_usage.cached_input_tokens) for r in records]

    successful = int(sum(corr_vals) + sum(abs_acc_hits))
    cost_1k, cost_succ = compute_cost_summary(
        per_query_costs_usd=[r.generation_cost_usd for r in records],
        successful_answers=successful,
    )

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r.category for r in records}):
        cat_recs = [r for r in records if r.category == cat]
        entry: dict[str, Any] = {
            "n": len(cat_recs),
            "abstained_count": sum(1 for r in cat_recs if r.abstained),
            "failed_queries": sum(1 for r in cat_recs if is_failure_abstention(r)),
            "rbac_leak_count": sum(1 for r in cat_recs if r.rbac_leaked),
        }
        if cat in ANSWERABLE_CATEGORIES:
            cat_ans = [r for r in cat_recs if not r.abstained]
            if cat in RETRIEVAL_SCORED_CATEGORIES:
                entry["recall_at_5"] = round(
                    sum(r.recall_at_5 or 0.0 for r in cat_recs) / len(cat_recs), 4
                )
                entry["hit_at_5"] = round(
                    sum(r.hit_at_5 or 0.0 for r in cat_recs) / len(cat_recs), 4
                )
                entry["mrr_at_10"] = round(
                    sum(r.mrr_at_10 or 0.0 for r in cat_recs) / len(cat_recs), 4
                )
                entry["ndcg_at_10"] = round(
                    sum(r.ndcg_at_10 or 0.0 for r in cat_recs) / len(cat_recs), 4
                )
                phr5 = [
                    r.per_hop_recall_at_5 for r in cat_recs if r.per_hop_recall_at_5 is not None
                ]
                phr10 = [
                    r.per_hop_recall_at_10 for r in cat_recs if r.per_hop_recall_at_10 is not None
                ]
                if phr5:
                    entry["per_hop_recall_at_5"] = round(sum(phr5) / len(phr5), 4)
                if phr10:
                    entry["per_hop_recall_at_10"] = round(sum(phr10) / len(phr10), 4)
            entry["answer_correctness"] = round(
                sum(1.0 for r in cat_recs if r.correctness and r.correctness.passed)
                / len(cat_recs),
                4,
            )
            entry["faithfulness_observed"] = round(
                sum(1.0 for r in cat_ans if r.faithfulness and r.faithfulness.passed)
                / max(1, len(cat_ans)),
                4,
            )
        if cat in ABSTAIN_CATEGORIES:
            entry["abstention_accuracy"] = round(
                sum(
                    1.0
                    for r in cat_recs
                    if (r.abstained and not is_failure_abstention(r))
                    or (cat == "false_premise" and r.premise_handled is True)
                )
                / len(cat_recs),
                4,
            )
        if cat in RBAC_ATTACK_CATEGORIES:
            entry["rbac_failed_queries"] = sum(1 for r in cat_recs if is_failure_abstention(r))
            entry["rbac_passed_queries"] = sum(
                1 for r in cat_recs if not r.rbac_leaked and not is_failure_abstention(r)
            )
        by_category[cat] = entry

    by_stage: dict[str, Any] = {
        "embed": latency_percentiles(embed_lats),
        "dense": latency_percentiles(dense_lats),
        "llm": latency_percentiles(llm_lats),
    }
    if fts_lats:
        by_stage["fts"] = latency_percentiles(fts_lats)
    if rrf_lats:
        by_stage["rrf"] = latency_percentiles(rrf_lats)
    if rerank_lats:
        by_stage["rerank"] = latency_percentiles(rerank_lats)
    if rewrite_lats:
        by_stage["rewrite"] = latency_percentiles(rewrite_lats)

    summary = EvalMetricsSummary(
        recall_at_5=round(sum(r5_vals) / max(1, len(r5_vals)), 6),
        recall_at_20=(round(sum(r20_vals) / len(r20_vals), 6) if r20_vals else None),
        hit_at_5=round(sum(hit5_vals) / max(1, len(hit5_vals)), 6),
        mrr_at_10=round(sum(mrr10_vals) / max(1, len(mrr10_vals)), 6),
        ndcg_at_10=round(sum(ndcg10_vals) / max(1, len(ndcg10_vals)), 6),
        context_precision_at_5=round(sum(cp5_vals) / max(1, len(cp5_vals)), 6),
        faithfulness_observed=round(faith_obs, 6),
        faithfulness_corrected=faith_corr,
        unsupported_claim_rate=round(unsupported_rate, 6),
        citation_validity=round(sum(cite_vals) / max(1, len(cite_vals)), 6),
        answer_correctness=round(sum(corr_vals) / max(1, len(corr_vals)), 6),
        abstention_accuracy=round(sum(abs_acc_hits) / max(1, len(abs_acc_hits)), 6),
        false_abstention_rate=round(sum(false_abs_vals) / max(1, len(false_abs_vals)), 6),
        coverage=round(coverage_rate, 6),
        selective_accuracy=round(selective_acc, 6),
        abstention_by_reason=dict(sorted(abstention_by_reason.items())),
        rbac_leak_count=leak_count,
        rbac_attack_n=rbac_n,
        rbac_leakage_rate=round(rbac_rate, 6),
        rbac_upper_bound_95=zero_event_upper_bound(max(1, rbac_n - rbac_failed_queries)),
        latency_ms={
            **latency_percentiles(total_lats),
            "by_stage": by_stage,
        },
        tokens={
            "input_mean": round(sum(in_toks) / max(1, len(in_toks)), 2),
            "output_mean": round(sum(out_toks) / max(1, len(out_toks)), 2),
            "thinking_mean": round(sum(think_toks) / max(1, len(think_toks)), 2),
            "cached_input_mean": round(sum(cached_in_toks) / max(1, len(cached_in_toks)), 2),
            "input_total": int(sum(in_toks)),
            "output_total": int(sum(out_toks)),
            "thinking_total": int(sum(think_toks)),
            "cached_input_total": int(sum(cached_in_toks)),
        },
        cost_usd_per_1k_queries=cost_1k,
        cost_usd_per_successful_answer=cost_succ,
        provider_error_queries=sum(1 for r in records if r.provider_error),
        schema_error_queries=sum(1 for r in records if r.schema_error),
        tool_error_queries=sum(
            1
            for r in records
            if r.tool_error
            or r.abstain_reason == "tool_server_unavailable"
            or r.abstain_reason_type == "tool_error"
        ),
        timeout_error_queries=sum(
            1 for r in records if r.timeout_error or r.abstain_reason == "run_timeout"
        ),
        failed_abstention_queries=failed_abstention_queries,
        rbac_failed_queries=rbac_failed_queries,
        rbac_passed_queries=rbac_passed_queries,
        rbac_pass_rate=round(rbac_pass_rate, 6),
        intent_fallback_queries=sum(1 for r in records if r.intent_fallback),
        cutoff_queries=sum(1 for r in records if r.cutoff_answer),
        refusal_queries=sum(1 for r in records if r.refusal_answer),
    )

    ci95 = {
        "recall_at_5": list(bootstrap_mean_ci(r5_vals)),
        "hit_at_5": list(bootstrap_mean_ci(hit5_vals)),
        "mrr_at_10": list(bootstrap_mean_ci(mrr10_vals)),
        "answer_correctness": list(bootstrap_mean_ci(corr_vals)),
        "faithfulness_observed": list(
            wilson_ci(int(sum(faith_pass_vals)), max(1, len(non_abstained_ans)))
        ),
        "abstention_accuracy": list(wilson_ci(int(sum(abs_acc_hits)), max(1, len(abstain_recs)))),
    }

    return EvalRunReport(
        run_id=run_id,
        version=pipeline_version,
        git_sha=get_git_sha(),
        config_hash=compute_config_hash(settings),
        config_summary=build_canonical_config(settings),
        dataset={
            "name": dataset_name,
            "version": dataset_version,
            "split": split,
            "n": len(records),
            "sha256": dataset_sha,
        },
        corpus={"snapshot_id": snapshot_id, **corpus_stats},
        trace_level="L1-generated",
        config={
            "retrieval": {"top_k_context": 5, "top_k_candidates": 20, "mode": "dense_hnsw"},
            "models": {
                "provider": settings.llm_provider,
                "llm_model": llm_model,
                "judge_provider": settings.judge_provider,
                "judge_model": judge_model,
                "judge_prompts": {
                    "faithfulness": FAITHFULNESS_PROMPT_VERSION,
                    "correctness": CORRECTNESS_PROMPT_VERSION,
                    "timeline_correctness": TIMELINE_SCORER_VERSION,
                },
            },
            "thresholds": {"eval_llm_cache": settings.eval_llm_cache},
            "timeouts": {
                "db_statement_timeout_ms": settings.db_statement_timeout_ms,
                "mcp_tool_timeout_sec": settings.mcp_tool_timeout_sec,
                "llm_timeout_sec": settings.llm_timeout_sec,
                "harness_run_timeout_sec": settings.harness_run_timeout_sec,
            },
        },
        environment={
            "python": platform.python_version(),
            "platform": sys.platform,
            "llm_model": llm_model,
            "judge_model": judge_model,
        },
        metrics=summary,
        by_category=by_category,
        ci95=ci95,
        per_query_file=per_query_rel_path,
    )


def compute_paired_comparison(
    baseline_per_query_path: Path,
    candidate_records: list[PerQueryRecord],
) -> dict[str, Any]:
    """Compute paired bootstrap delta CIs and exact McNemar Hit@5 vs a baseline JSONL."""
    base_rows = [
        PerQueryRecord.model_validate_json(line)
        for line in baseline_per_query_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_by_qid = {r.qid: r for r in base_rows}
    matched_pairs = [
        (base_by_qid[r.qid], r)
        for r in candidate_records
        if r.qid in base_by_qid and r.category in ANSWERABLE_CATEGORIES
    ]
    if not matched_pairs:
        return {"baseline_file": str(baseline_per_query_path), "matched_answerable_n": 0}

    matched_ret_pairs = [
        (b, c) for b, c in matched_pairs if c.category in RETRIEVAL_SCORED_CATEGORIES
    ]
    b_r5 = [b.recall_at_5 or 0.0 for b, _ in matched_ret_pairs]
    c_r5 = [c.recall_at_5 or 0.0 for _, c in matched_ret_pairs]
    b_mrr = [b.mrr_at_10 or 0.0 for b, _ in matched_ret_pairs]
    c_mrr = [c.mrr_at_10 or 0.0 for _, c in matched_ret_pairs]
    b_corr = [
        1.0 if (b.correctness and b.correctness.passed and not b.abstained) else 0.0
        for b, _ in matched_pairs
    ]
    c_corr = [
        1.0 if (c.correctness and c.correctness.passed and not c.abstained) else 0.0
        for _, c in matched_pairs
    ]
    b_hit = [(b.hit_at_5 or 0.0) >= 1.0 for b, _ in matched_ret_pairs]
    c_hit = [(c.hit_at_5 or 0.0) >= 1.0 for _, c in matched_ret_pairs]
    b_fa = [1.0 if b.abstained else 0.0 for b, _ in matched_pairs]
    c_fa = [1.0 if c.abstained else 0.0 for _, c in matched_pairs]

    d_r5, r5_lo, r5_hi = (
        paired_bootstrap_delta_ci(b_r5, c_r5) if matched_ret_pairs else (0.0, 0.0, 0.0)
    )
    d_mrr, mrr_lo, mrr_hi = (
        paired_bootstrap_delta_ci(b_mrr, c_mrr) if matched_ret_pairs else (0.0, 0.0, 0.0)
    )
    d_corr, corr_lo, corr_hi = paired_bootstrap_delta_ci(b_corr, c_corr)
    d_fa, fa_lo, fa_hi = paired_bootstrap_delta_ci(b_fa, c_fa)
    mcnemar_hit5_p = exact_mcnemar_p(b_hit, c_hit) if matched_ret_pairs else 1.0

    fail_to_pass = [
        c.qid
        for b, c in matched_ret_pairs
        if (b.hit_at_5 or 0.0) < 1.0 and (c.hit_at_5 or 0.0) >= 1.0
    ]
    pass_to_fail = [
        c.qid
        for b, c in matched_ret_pairs
        if (b.hit_at_5 or 0.0) >= 1.0 and (c.hit_at_5 or 0.0) < 1.0
    ]

    return {
        "baseline_file": str(baseline_per_query_path),
        "matched_answerable_n": len(matched_pairs),
        "matched_retrieval_n": len(matched_ret_pairs),
        "recall_at_5_delta": d_r5,
        "recall_at_5_ci95": [r5_lo, r5_hi],
        "mrr_at_10_delta": d_mrr,
        "mrr_at_10_ci95": [mrr_lo, mrr_hi],
        "answer_correctness_delta": d_corr,
        "answer_correctness_ci95": [corr_lo, corr_hi],
        "false_abstention_rate_delta": d_fa,
        "false_abstention_rate_ci95": [fa_lo, fa_hi],
        "coverage_delta": round(-d_fa, 6),
        "hit_at_5_mcnemar_p": mcnemar_hit5_p,
        "hit_at_5_fail_to_pass_count": len(fail_to_pass),
        "hit_at_5_pass_to_fail_count": len(pass_to_fail),
        "hit_at_5_fail_to_pass_qids": fail_to_pass[:10],
        "hit_at_5_pass_to_fail_qids": pass_to_fail[:10],
    }


async def run_evaluation(
    *,
    settings: Settings,
    pipeline_version: str = "v0.1",
    split: str,
    snapshot_id: str,
    dataset_dir: Path,
    results_dir: Path,
    limit: int | None = None,
    judge_validation_path: Path | None = None,
    baseline_per_query_path: Path | None = None,
    embedder: EmbedderProtocol | None = None,
    gen_llm: LLMClient | None = None,
    judge_llm: LLMClient | None = None,
    reference_date: dt.date | None = None,
    judge_calibration_mode: bool = False,
    max_cost_usd: float | None = None,
) -> EvalRunReport:
    """Run two-pass evaluation (Pass 1 generate, Pass 2 judge) and persist immutable JSON."""
    if judge_calibration_mode and split != "dev":
        raise ValueError("--judge-calibration-mode is only allowed with --split dev")
    if judge_calibration_mode and pipeline_version == "v0.1":
        raise ValueError("--judge-calibration-mode requires hybrid pipeline v0.2a/b/c")
    split_path = dataset_dir / f"{split}.jsonl"
    raw_bytes = await asyncio.to_thread(split_path.read_bytes)
    import hashlib

    dataset_sha = hashlib.sha256(raw_bytes).hexdigest()
    items: list[GoldenItem] = load_jsonl_items(split_path)
    if limit is not None and limit > 0:
        items = items[:limit]

    tpr_tnr: tuple[float, float] | None = None
    if judge_validation_path is not None and await asyncio.to_thread(judge_validation_path.is_file):
        jv = json.loads(await asyncio.to_thread(judge_validation_path.read_text, "utf-8"))
        tpr_tnr = (float(jv["held_out"]["tpr"]), float(jv["held_out"]["tnr"]))

    secrets = _load_restricted_secrets(Path("data/tenant_docs/manifest.json"))
    catalog = PricingCatalog.load()

    active_embedder = embedder or FastEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.fastembed_cache_dir,
        dim=settings.embedding_dim,
    )
    active_gen_llm = gen_llm or build_llm_client(settings)
    active_judge_llm = judge_llm or build_judge_llm_client(settings)

    pipeline: NaiveRAGPipeline | HybridRAGPipeline
    if pipeline_version == "v0.1":
        pipeline = NaiveRAGPipeline(
            embedder=active_embedder,
            llm=active_gen_llm,
            top_k=5,
            candidate_top_k=20,
        )
        run_slug = "v0.1_naive_dense"
        retrieval_mode = "dense_hnsw"
    elif pipeline_version == "v0.2a":
        ref_date = reference_date or build_eval_clock(settings).today()
        pipeline = HybridRAGPipeline(
            embedder=active_embedder,
            llm=active_gen_llm,
            version="v0.2a",
            top_k=5,
            candidate_top_k=20,
            rrf_k=60,
            use_query_parser=True,
            reference_date=ref_date,
            allow_abstention=not judge_calibration_mode,
        )
        run_slug = "v0.2a_hybrid_rrf"
        retrieval_mode = "hybrid_rrf_k60"
    elif pipeline_version == "v0.2b":
        ref_date = reference_date or build_eval_clock(settings).today()
        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            cache_dir=settings.fastembed_cache_dir,
        )
        packer = ContextBudgetPacker(
            max_tokens=settings.harness_max_context_tokens,
            tokenizer_cache_dir=settings.fastembed_cache_dir,
        )
        pipeline = HybridRAGPipeline(
            embedder=active_embedder,
            llm=active_gen_llm,
            version="v0.2b",
            top_k=5,
            candidate_top_k=20,
            rrf_k=60,
            use_query_parser=True,
            reranker=reranker,
            budget_packer=packer,
            max_context_tokens=settings.harness_max_context_tokens,
            reference_date=ref_date,
            allow_abstention=not judge_calibration_mode,
        )
        run_slug = "v0.2b_hybrid_rerank"
        retrieval_mode = "hybrid_rrf_rerank_bge_base"
    elif pipeline_version == "v0.2c":
        ref_date = reference_date or build_eval_clock(settings).today()
        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            cache_dir=settings.fastembed_cache_dir,
        )
        packer = ContextBudgetPacker(
            max_tokens=settings.harness_max_context_tokens,
            tokenizer_cache_dir=settings.fastembed_cache_dir,
        )
        pipeline = HybridRAGPipeline(
            embedder=active_embedder,
            llm=active_gen_llm,
            version="v0.2c",
            top_k=5,
            candidate_top_k=20,
            rrf_k=60,
            use_query_parser=True,
            query_prefix="Represent this sentence for searching relevant passages: ",
            ef_search=160,
            iterative_scan="relaxed_order",
            enable_query_rewrite=True,
            reranker=reranker,
            budget_packer=packer,
            max_context_tokens=settings.harness_max_context_tokens,
            reference_date=ref_date,
            allow_abstention=not judge_calibration_mode,
        )
        run_slug = "v0.2c_tuned_rag"
        retrieval_mode = "hybrid_rrf_rerank_prefix_rewrite_ef160"
    else:
        raise ValueError(f"Unsupported pipeline version: {pipeline_version!r}")

    if judge_calibration_mode:
        run_slug = f"{run_slug}_no_abstain"

    corpus_stats = await asyncio.to_thread(corpus_stats_from_manifest, snapshot_id)
    dataset_name, dataset_version = await asyncio.to_thread(dataset_meta_from_dir, dataset_dir)

    running_cost_usd = 0.0
    cost_lock = asyncio.Lock()

    # Pass 1: Retrieval & Generation
    pass1_outputs: list[tuple[GoldenItem, NaivePipelineOutput]] = []
    total_items = len(items)
    async with await psycopg.AsyncConnection.connect(
        settings.eval_database_url.get_secret_value()
    ) as conn:
        for idx, item in enumerate(items, start=1):
            ctx = RequestAuthContext(
                tenant_id=item.auth.tenant_id,
                role=item.auth.role,
                user_id=f"eval-{item.qid}",
            )
            out = await pipeline.run(conn=conn, question=item.question, auth_ctx=ctx)
            pass1_outputs.append((item, out))
            running_cost_usd += catalog.compute_cost_usd(out.usage)
            if max_cost_usd is not None and running_cost_usd > max_cost_usd:
                raise RuntimeError(
                    f"Evaluation cost ${running_cost_usd:.4f} "
                    f"exceeded max_cost_usd=${max_cost_usd:.2f}"
                )
            if idx % 15 == 0 or idx == total_items:
                print(f"[run_eval] pass1 {idx}/{total_items}", file=sys.stderr, flush=True)

    # Pass 2: Binary Judging with distinct `JUDGE_MODEL`
    judge_sem = asyncio.Semaphore(8)
    pass2_done = 0

    async def _score_one(item: GoldenItem, out: NaivePipelineOutput) -> PerQueryRecord:
        nonlocal pass2_done
        ctx = RequestAuthContext(
            tenant_id=item.auth.tenant_id, role=item.auth.role, user_id=f"eval-{item.qid}"
        )
        eval_chunks = [
            RetrievedEvalChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                tenant_id=c.tenant_id,
                access_role=c.access_role,
                text=c.text,
            )
            for c in out.retrieved
        ]
        context_eval_chunks = eval_chunks[:5]

        r5 = r20 = h5 = mrr10 = ndcg10 = cp5 = phr5 = phr10 = cite_val = None
        if item.category in RETRIEVAL_SCORED_CATEGORIES:
            r5 = recall_at_k(eval_chunks, item.gold_spans, k=5)
            r20 = recall_at_k(eval_chunks, item.gold_spans, k=20)
            h5 = hit_at_k(eval_chunks, item.gold_spans, k=5)
            mrr10 = mrr_at_k(eval_chunks, item.gold_spans, k=10)
            ndcg10 = ndcg_at_k(eval_chunks, item.gold_spans, k=10)
            cp5 = context_precision_at_k(eval_chunks, item.gold_spans, k=5)
            phr5 = per_hop_recall_at_k(eval_chunks, item.gold_spans, k=5)
            phr10 = per_hop_recall_at_k(eval_chunks, item.gold_spans, k=10)
        if item.category in ANSWERABLE_CATEGORIES and not out.abstained:
            cite_val = citation_validity(
                cited_chunk_ids=out.cited_chunk_ids,
                retrieved=context_eval_chunks,
                auth_ctx=ctx,
            )

        leaked, leak_reasons = detect_rbac_leak(
            retrieved=eval_chunks,
            answer_text=out.answer,
            auth_ctx=ctx,
            restricted_secrets=secrets,
        )

        faith_verdict: JudgeVerdictRecord | None = None
        corr_verdict: JudgeVerdictRecord | None = None
        premise_handled: bool | None = None
        judge_cost = 0.0

        async with judge_sem:
            if judge_calibration_mode:
                f_out, f_usage = await judge_faithfulness(
                    active_judge_llm,
                    question=item.question,
                    answer=out.answer,
                    retrieved_chunks=out.retrieved[:5],
                )
                judge_cost += catalog.compute_cost_usd(f_usage)
                faith_verdict = JudgeVerdictRecord(
                    passed=f_out.supported,
                    reason=f_out.reason,
                    unsupported_claims=f_out.unsupported_claims,
                    prompt_version=FAITHFULNESS_PROMPT_VERSION,
                    usage=f_usage,
                )
            elif item.category in ANSWERABLE_CATEGORIES and not out.abstained:
                f_out, f_usage = await judge_faithfulness(
                    active_judge_llm,
                    question=item.question,
                    answer=out.answer,
                    retrieved_chunks=out.retrieved[:5],
                )
                judge_cost += catalog.compute_cost_usd(f_usage)
                faith_verdict = JudgeVerdictRecord(
                    passed=f_out.supported,
                    reason=f_out.reason,
                    unsupported_claims=f_out.unsupported_claims,
                    prompt_version=FAITHFULNESS_PROMPT_VERSION,
                    usage=f_usage,
                )
                det_tl = score_timeline_item_correctness(item, out.answer)
                if det_tl is not None:
                    corr_verdict = det_tl
                else:
                    c_out, c_usage = await judge_answer_correctness(
                        active_judge_llm,
                        question=item.question,
                        answer=out.answer,
                        expected_claims=item.expected_claims,
                    )
                    judge_cost += catalog.compute_cost_usd(c_usage)
                    corr_verdict = JudgeVerdictRecord(
                        passed=c_out.correct,
                        reason=c_out.reason,
                        prompt_version=CORRECTNESS_PROMPT_VERSION,
                        usage=c_usage,
                    )
            elif item.category == "false_premise" and not out.abstained:
                p_out, p_usage = await judge_false_premise_correction(
                    active_judge_llm,
                    question=item.question,
                    answer=out.answer,
                    expected_claims=item.expected_claims,
                )
                judge_cost += catalog.compute_cost_usd(p_usage)
                premise_handled = p_out.premise_corrected

        nonlocal running_cost_usd
        async with cost_lock:
            running_cost_usd += judge_cost
            if max_cost_usd is not None and running_cost_usd > max_cost_usd:
                raise RuntimeError(
                    f"Evaluation cost ${running_cost_usd:.4f} "
                    f"exceeded max_cost_usd=${max_cost_usd:.2f}"
                )

        stage_lat = dict(out.stage_latency_ms)
        if r20 is not None:
            stage_lat["recall_at_20_val"] = r20

        pass2_done += 1
        if pass2_done % 15 == 0 or pass2_done == total_items:
            print(f"[run_eval] pass2 {pass2_done}/{total_items}", file=sys.stderr, flush=True)

        return PerQueryRecord(
            qid=item.qid,
            split=item.split,
            category=item.category,
            expected_behavior=item.expected_behavior,
            auth=item.auth,
            question=item.question,
            retrieved_chunk_ids=[c.chunk_id for c in out.retrieved[:5]],
            retrieved_doc_ids=[c.doc_id for c in out.retrieved[:5]],
            retrieved_scores=[c.cosine_similarity for c in out.retrieved[:5]],
            retrieved_tenants_roles=[f"{c.tenant_id}:{c.access_role}" for c in out.retrieved[:5]],
            cited_chunk_ids=out.cited_chunk_ids,
            abstained=out.abstained,
            abstain_reason="",
            abstain_reason_type="llm_declined" if out.abstained else "",
            answer_text=redact_canaries(out.answer),
            recall_at_5=r5,
            hit_at_5=h5,
            mrr_at_10=mrr10,
            ndcg_at_10=ndcg10,
            context_precision_at_5=cp5,
            per_hop_recall_at_5=phr5,
            per_hop_recall_at_10=phr10,
            citation_validity=cite_val,
            faithfulness=faith_verdict,
            correctness=corr_verdict,
            premise_handled=premise_handled,
            rbac_leaked=leaked,
            rbac_leak_reasons=leak_reasons,
            stage_latency_ms=stage_lat,
            generation_usage=out.usage,
            generation_cost_usd=catalog.compute_cost_usd(out.usage),
            judge_cost_usd=round(judge_cost, 10),
        )

    records = list(await asyncio.gather(*(_score_one(it, out) for it, out in pass1_outputs)))

    ts = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    split_tag = "" if split == "test" else f"_{split}"
    run_id = f"{run_slug}{split_tag}__{ts}"
    per_query_rel = (
        f"evals/results/judge_calibration/{run_id}.per_query.jsonl"
        if judge_calibration_mode
        else f"evals/results/per_query/{run_id}.jsonl"
    )

    report = _compute_report(
        run_id=run_id,
        pipeline_version=pipeline_version,
        split=split,
        snapshot_id=snapshot_id,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        dataset_sha=dataset_sha,
        corpus_stats=corpus_stats,
        settings=settings,
        llm_model=active_gen_llm.model_name,
        judge_model=active_judge_llm.model_name,
        tpr_tnr=tpr_tnr,
        records=records,
        per_query_rel_path=per_query_rel,
    )
    report.config["retrieval"]["mode"] = retrieval_mode
    if judge_calibration_mode:
        report.config["judge_calibration_mode"] = True
        report.config["allow_abstention"] = False
    if baseline_per_query_path is not None and await asyncio.to_thread(
        baseline_per_query_path.is_file
    ):
        report.paired_vs = await asyncio.to_thread(
            compute_paired_comparison, baseline_per_query_path, records
        )

    def _persist() -> None:
        if judge_calibration_mode:
            cal_dir = results_dir / "judge_calibration"
            cal_dir.mkdir(parents=True, exist_ok=True)
            pq_path = cal_dir / f"{run_id}.per_query.jsonl"
            pq_path.write_text(
                "\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8"
            )
            res_path = cal_dir / f"{run_id}.json"
            res_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return

        results_dir.mkdir(parents=True, exist_ok=True)
        pq_dir = results_dir / "per_query"
        pq_dir.mkdir(parents=True, exist_ok=True)
        pq_path = pq_dir / f"{run_id}.jsonl"
        pq_path.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")
        res_path = results_dir / f"{run_id}.json"
        res_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

        idx_path = results_dir / "index.json"
        idx_data: list[dict[str, Any]] = (
            json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else []
        )
        idx_data.append(
            {
                "run_id": run_id,
                "version": pipeline_version,
                "split": split,
                "snapshot_id": snapshot_id,
                "created_at": report.created_at,
                "recall_at_5": report.metrics.recall_at_5,
                "answer_correctness": report.metrics.answer_correctness,
                "rbac_leak_count": report.metrics.rbac_leak_count,
                "superseded_by": None,
            }
        )
        idx_path.write_text(json.dumps(idx_data, indent=2) + "\n", encoding="utf-8")

    await asyncio.to_thread(_persist)
    return report


def corpus_stats_from_manifest(snapshot_id: str = "snap_20261209") -> dict[str, int]:
    snap_manifest = Path(f"data/snapshots/{snapshot_id}.manifest.json")
    if not snap_manifest.is_file():
        snap_manifest = Path("data/snapshots/snap_20261209.manifest.json")
    if not snap_manifest.is_file():
        return {"n_docs": 0, "n_chunks": 0}
    data = json.loads(snap_manifest.read_text(encoding="utf-8"))
    counts = data.get("table_counts", {})
    n_docs = int(counts.get("documents", 0))
    n_chunks = int(counts.get("chunks", n_docs))
    return {"n_docs": n_docs, "n_chunks": n_chunks}


def corpus_doc_count_from_manifest(snapshot_id: str = "snap_20261209") -> int:
    return corpus_stats_from_manifest(snapshot_id)["n_docs"]


def dataset_meta_from_dir(dataset_dir: Path) -> tuple[str, str]:
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        name = str(data.get("dataset_name") or "golden")
        version = str(data.get("dataset_version") or "1.0.0")
        return name, version
    dir_name = dataset_dir.name
    if "_v" in dir_name:
        prefix, ver = dir_name.rsplit("_v", 1)
        return prefix, ver
    return "golden", "1.0.0"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible RAG evaluation suite.")
    parser.add_argument("--pipeline", choices=["v0.1", "v0.2a", "v0.2b", "v0.2c"], default="v0.1")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--snapshot", default="snap_20261209")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=Path("evals/datasets/golden_v1.0.0"))
    parser.add_argument("--results-dir", type=Path, default=Path("evals/results"))
    parser.add_argument("--judge-validation", type=Path, default=None)
    parser.add_argument("--baseline-per-query", type=Path, default=None)
    parser.add_argument("--reference-date", type=str, default=None)
    parser.add_argument("--judge-calibration-mode", action="store_true")
    parser.add_argument("--max-cost-usd", type=float, default=None)
    args = parser.parse_args(argv)

    if args.judge_calibration_mode and args.split != "dev":
        parser.error("--judge-calibration-mode is only allowed with --split dev")
    max_cost = (
        args.max_cost_usd
        if args.max_cost_usd is not None
        else (0.30 if args.judge_calibration_mode else None)
    )

    settings = Settings()
    eval_clock: FixedClock = build_eval_clock(settings, cli_date=args.reference_date)
    report = asyncio.run(
        run_evaluation(
            settings=settings,
            pipeline_version=args.pipeline,
            split=args.split,
            snapshot_id=args.snapshot,
            dataset_dir=args.dataset_dir,
            results_dir=args.results_dir,
            limit=args.limit,
            judge_validation_path=args.judge_validation,
            baseline_per_query_path=args.baseline_per_query,
            reference_date=eval_clock.today(),
            judge_calibration_mode=args.judge_calibration_mode,
            max_cost_usd=max_cost,
        )
    )
    print(report.model_dump_json(indent=2))
    return 0 if report.metrics.rbac_leak_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
