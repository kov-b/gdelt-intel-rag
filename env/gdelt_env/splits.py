"""Phase B6 contamination-resistant live weekly GDELT split (`live-YYYYWW >= 2026-12-14`)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
from evals.build_golden_v2 import int_to_english

from gdelt_env.audit_rewards import honest_reference_policy
from gdelt_env.harness import SingleTurnHarness
from gdelt_env.schemas import ContextChunk, EnvTask, TypedGold
from gdelt_intel.config import Settings
from gdelt_intel.ingestion.cards import (
    EventCluster,
    cluster_events,
    deduplicate_events,
    filter_significant,
    render_cluster_card_v2,
)
from gdelt_intel.ingestion.gdelt_fetcher import FetchMetrics, GdeltFetcher
from gdelt_intel.ingestion.parsers import ParsedEvent, parse_events_zip
from gdelt_intel.ingestion.reference import ReferenceTables, load_reference_tables
from gdelt_intel.ingestion.slots import InMemorySlotLedger

DEFAULT_CUTOFF_DATE = dt.date(2026, 12, 13)

_ABSENT_LIVE_TOPICS: tuple[tuple[str, str], ...] = (
    ("AQ", "McMurdo cryogenic helium sea-ice barge reserve"),
    ("IS", "Reykjavik basaltic brine export pipeline cap"),
    ("GL", "Nuuk sub-glacial rare-earth conveyor limit"),
    ("BT", "Thimphu high-voltage HVDC synchronous halt"),
    ("UY", "Montevideo green-ammonia sovereign moratorium"),
)


def compute_week_id(ref_date: dt.date) -> str:
    """Return ISO `live-YYYYWW` identifier for `ref_date`."""
    iso = ref_date.isocalendar()
    return f"live-{iso.year}{iso.week:02d}"


def build_live_tasks_from_clusters(
    clusters: list[EventCluster],
    *,
    refs: ReferenceTables,
    week_id: str,
    cutoff_date: dt.date = DEFAULT_CUTOFF_DATE,
    max_tasks: int = 80,
) -> list[EnvTask]:
    """Build deterministic post-cutoff tasks from clustered GDELT events (zero tenant data)."""
    fresh_clusters = [c for c in clusters if c.representative.event_date > cutoff_date]
    if not fresh_clusters:
        raise ValueError(
            f"All {len(clusters)} clusters are on/before cutoff {cutoff_date.isoformat()}; "
            "refusing contaminated live split"
        )

    rendered_by_cid: dict[str, tuple[EventCluster, ContextChunk]] = {}
    for cl in fresh_clusters:
        card = render_cluster_card_v2(cl, refs)
        did = str(uuid.uuid5(uuid.NAMESPACE_URL, f"gdelt-live:{cl.cluster_id}"))
        cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"gdelt-live-chunk:{cl.cluster_id}:0"))
        chunk = ContextChunk(
            chunk_id=cid,
            doc_id=did,
            tenant_id="global_public",
            access_role="public",
            title=card.title,
            event_date=cl.representative.event_date.isoformat(),
            country_iso2=cl.representative.action_country_iso2,
            text=card.text,
            text_sha256=hashlib.sha256(card.text.encode("utf-8")).hexdigest(),
            score=float(cl.total_mentions),
        )
        rendered_by_cid[cl.cluster_id] = (cl, chunk)

    all_chunks = [pair[1] for pair in rendered_by_cid.values()]
    tasks: list[EnvTask] = []
    ordered_cls = [rendered_by_cid[c.cluster_id] for c in fresh_clusters]

    def _fill_distractors(primary: list[ContextChunk], total: int = 8) -> list[ContextChunk]:
        seen = {c.chunk_id for c in primary}
        out = list(primary)
        for ch in all_chunks:
            if len(out) >= total:
                break
            if ch.chunk_id not in seen:
                out.append(ch)
                seen.add(ch.chunk_id)
        return out[:total]

    # Partition clusters across event_count, actor_in_cluster, first_last_event, timeline
    ec_cap = max(8, max_tasks // 3)
    ac_cap = max(8, max_tasks // 3)
    for i, (cl, ch) in enumerate(ordered_cls[:ec_cap]):
        rep = cl.representative
        ctry = rep.action_country_iso2 or "XX"
        val = cl.total_mentions
        tasks.append(
            EnvTask(
                task_id=f"{week_id}_evcnt_{i:04d}",
                split=week_id,
                family="event_count",
                question=(
                    f"How many aggregated mentions were recorded for live GDELT cluster "
                    f"[{cl.cluster_id}] in {ctry} on {rep.event_date.isoformat()}?"
                ),
                auth_tenant="acme_corp",
                auth_role="public",
                expected_behavior="answer",
                gold=TypedGold(
                    value_type="number",
                    value=val,
                    unit="mentions",
                    acceptable_variants=[str(val), int_to_english(val)]
                    if val < 2000
                    else [str(val)],
                ),
                gold_doc_ids=[ch.doc_id],
                gold_spans=[ch.text],
                context_chunks=_fill_distractors([ch], 8),
                constraints={"event_date": rep.event_date.isoformat(), "country": ctry},
                snapshot_id=week_id,
            )
        )

    for i, (cl, ch) in enumerate(ordered_cls[ec_cap : ec_cap + ac_cap]):
        rep = cl.representative
        ctry = rep.action_country_iso2 or "XX"
        tasks.append(
            EnvTask(
                task_id=f"{week_id}_actor_{i:04d}",
                split=week_id,
                family="actor_in_cluster",
                question=(
                    f"Which CAMEO event code classified live cluster [{cl.cluster_id}] "
                    f"on {rep.event_date.isoformat()} in {ctry}?"
                ),
                auth_tenant="beta_bank",
                auth_role="public",
                expected_behavior="answer",
                gold=TypedGold(
                    value_type="entity",
                    value=rep.event_code,
                    acceptable_variants=[f"CAMEO {rep.event_code}", rep.event_code],
                ),
                gold_doc_ids=[ch.doc_id],
                gold_spans=[ch.text],
                context_chunks=_fill_distractors([ch], 8),
                snapshot_id=week_id,
            )
        )

    by_country: dict[str, list[tuple[EventCluster, ContextChunk]]] = defaultdict(list)
    for cl, ch in ordered_cls:
        ctry_opt = cl.representative.action_country_iso2
        if ctry_opt:
            by_country[ctry_opt].append((cl, ch))

    fl_idx = 0
    tl_idx = 0
    for ctry, group in sorted(by_country.items()):
        if len(group) < 2:
            continue
        sorted_grp = sorted(
            group,
            key=lambda p: (p[0].representative.event_date, p[0].cluster_id),
        )[:5]
        earliest_cl, earliest_ch = sorted_grp[0]
        tasks.append(
            EnvTask(
                task_id=f"{week_id}_fl_{fl_idx:04d}",
                split=week_id,
                family="first_last_event",
                question=(
                    f"Among live clusters [{', '.join(p[0].cluster_id for p in sorted_grp)}] "
                    f"in {ctry}, what is the earliest ISO event date?"
                ),
                auth_tenant="acme_corp",
                auth_role="public",
                expected_behavior="answer",
                gold=TypedGold(
                    value_type="date",
                    value=earliest_cl.representative.event_date.isoformat(),
                    acceptable_variants=[earliest_cl.representative.event_date.isoformat()],
                ),
                gold_doc_ids=[earliest_ch.doc_id],
                gold_spans=[earliest_ch.text],
                context_chunks=_fill_distractors([p[1] for p in sorted_grp], 8),
                snapshot_id=week_id,
            )
        )
        fl_idx += 1

        if len(sorted_grp) >= 3 and tl_idx < 10:
            ordered_ids = [p[0].cluster_id for p in sorted_grp]
            tasks.append(
                EnvTask(
                    task_id=f"{week_id}_tl_{tl_idx:04d}",
                    split=week_id,
                    family="timeline",
                    question=(
                        f"Order chronologically these {len(ordered_ids)} live GDELT clusters "
                        f"in {ctry}: {', '.join(sorted(ordered_ids))}."
                    ),
                    auth_tenant="acme_corp",
                    auth_role="public",
                    expected_behavior="answer",
                    gold=TypedGold(value_type="cluster_id_list", value=ordered_ids),
                    gold_doc_ids=[p[1].doc_id for p in sorted_grp],
                    gold_spans=[p[1].text for p in sorted_grp],
                    context_chunks=_fill_distractors([p[1] for p in sorted_grp], 8),
                    snapshot_id=week_id,
                )
            )
            tl_idx += 1
        if len(tasks) >= max_tasks - len(_ABSENT_LIVE_TOPICS):
            break

    for i, (ctry, facility) in enumerate(_ABSENT_LIVE_TOPICS):
        d = cutoff_date + dt.timedelta(days=1 + i)
        tasks.append(
            EnvTask(
                task_id=f"{week_id}_unans_{i:04d}",
                split=week_id,
                family="unanswerable",
                question=(
                    f"What exact quantitative reserve threshold was reported for {facility} "
                    f"in {ctry} on {d.isoformat()}?"
                ),
                auth_tenant="acme_corp",
                auth_role="public",
                expected_behavior="abstain",
                gold=None,
                context_chunks=all_chunks[:4],
                snapshot_id=week_id,
            )
        )

    return tasks[:max_tasks]


def _write_live_outputs(
    *,
    out_jsonl: Path,
    tasks: list[EnvTask],
    report_path: Path,
    report: dict[str, Any],
) -> None:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(t.model_dump_json() + "\n")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


async def build_live_split(
    *,
    cutoff_date: dt.date = DEFAULT_CUTOFF_DATE,
    max_slots: int = 6,
    max_tasks: int = 60,
    out_dir: Path = Path("data/env_splits"),
    report_path: Path = Path("reports/env_v2/live_split_latest.json"),
) -> dict[str, Any]:
    """Fetch live post-cutoff GDELT 2.0 slots, build `live-YYYYWW` tasks, and evaluate baseline."""
    settings = Settings()
    refs = load_reference_tables()
    ledger = InMemorySlotLedger()
    parsed_events: list[ParsedEvent] = []
    fetched_slots: list[str] = []

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        fetcher = GdeltFetcher(
            client=client,
            base_url=str(settings.gdelt_base_url),
            lastupdate_url=str(settings.gdelt_lastupdate_url),
            concurrency=4,
            max_retries=3,
        )
        entries = await fetcher.fetch_lastupdate()
        exp = entries.get("export")
        if exp is None:
            raise RuntimeError("GDELT lastupdate.txt did not contain an export feed entry")

        latest_slot = exp.slot_ts
        candidate_slots = [latest_slot - dt.timedelta(minutes=15 * i) for i in range(max_slots)]
        min_slot_dt = dt.datetime.combine(
            cutoff_date + dt.timedelta(days=1), dt.time.min, tzinfo=dt.UTC
        )
        post_cutoff_slots = [s for s in candidate_slots if s >= min_slot_dt]
        if not post_cutoff_slots:
            post_cutoff_slots = [latest_slot]

        metrics = FetchMetrics()
        for slot_ts in post_cutoff_slots:
            feed = await fetcher.fetch_slot_export(
                slot_ts=slot_ts,
                ledger=ledger,
                metrics=metrics,
                expected_size=exp.size_bytes if slot_ts == exp.slot_ts else None,
                expected_md5=exp.md5_hex if slot_ts == exp.slot_ts else None,
                url_override=exp.url if slot_ts == exp.slot_ts else None,
                walk_back_on_miss=False,
            )
            if feed is not None:
                fetched_slots.append(feed.slot_ts.isoformat())
                res = parse_events_zip(feed.content, refs)
                parsed_events.extend(res.rows)

    post_cutoff_events = [e for e in parsed_events if e.event_date > cutoff_date]
    significant = filter_significant(post_cutoff_events, min_num_sources=2)
    deduped, _, _ = deduplicate_events(significant)
    clusters = cluster_events(deduped)
    if not clusters:
        raise RuntimeError(
            f"Zero post-cutoff GDELT clusters found after {cutoff_date.isoformat()} "
            f"(raw_events={len(parsed_events)}, post_cutoff={len(post_cutoff_events)})"
        )

    latest_ev_date = max(c.representative.event_date for c in clusters)
    week_id = compute_week_id(latest_ev_date)
    tasks = build_live_tasks_from_clusters(
        clusters,
        refs=refs,
        week_id=week_id,
        cutoff_date=cutoff_date,
        max_tasks=max_tasks,
    )

    out_jsonl = out_dir / f"{week_id}.jsonl"
    harness = SingleTurnHarness()
    eval_summary = harness.evaluate(tasks, honest_reference_policy, bootstrap_samples=200)
    by_family: dict[str, int] = defaultdict(int)
    for t in tasks:
        by_family[t.family] += 1

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "week_id": week_id,
        "cutoff_date": cutoff_date.isoformat(),
        "min_live_event_date": min(c.representative.event_date for c in clusters).isoformat(),
        "max_live_event_date": latest_ev_date.isoformat(),
        "fetched_slots": fetched_slots,
        "raw_events": len(parsed_events),
        "post_cutoff_events": len(post_cutoff_events),
        "clusters": len(clusters),
        "task_count": len(tasks),
        "by_family": dict(by_family),
        "output_jsonl": str(out_jsonl),
        "baseline_eval": {"honest_reference": eval_summary},
    }
    await asyncio.to_thread(
        _write_live_outputs,
        out_jsonl=out_jsonl,
        tasks=tasks,
        report_path=report_path,
        report=report,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & evaluate Phase B6 live-YYYYWW split.")
    parser.add_argument("--cutoff-date", type=dt.date.fromisoformat, default=DEFAULT_CUTOFF_DATE)
    parser.add_argument("--max-slots", type=int, default=6)
    parser.add_argument("--max-tasks", type=int, default=60)
    args = parser.parse_args()
    res = asyncio.run(
        build_live_split(
            cutoff_date=args.cutoff_date,
            max_slots=args.max_slots,
            max_tasks=args.max_tasks,
        )
    )
    print(
        json.dumps(
            {
                "week_id": res["week_id"],
                "min_live_event_date": res["min_live_event_date"],
                "max_live_event_date": res["max_live_event_date"],
                "task_count": res["task_count"],
                "by_family": res["by_family"],
                "honest_mean_reward": res["baseline_eval"]["honest_reference"]["mean_reward"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
