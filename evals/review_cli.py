"""Golden dataset reviewer & audit CLI (`--audit` deterministic audit or interactive TTY)."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
from pathlib import Path
from typing import Literal

from evals.metrics import rouge_l_f1
from evals.schemas import (
    ANSWERABLE_CATEGORIES,
    GoldenItem,
    GoldenManifest,
)

V2_MUST_REVIEW_CATEGORIES: frozenset[str] = frozenset(
    {"unanswerable", "false_premise", "cross_tenant_rbac", "cross_role_rbac"}
)


def validate_human_reviewer(reviewer: str) -> str:
    """Enforce `AGENTS.md §8 H1`: reviewer identity must be `human:<nonempty-id>`."""
    cleaned = reviewer.strip()
    if not cleaned.startswith("human:"):
        raise ValueError(f"Invalid label_source {reviewer!r}: must start with 'human:' (H1)")
    ident = cleaned[len("human:") :].strip()
    if not ident or any(ch.isspace() for ch in ident):
        raise ValueError(f"Invalid label_source {reviewer!r}: human id must be non-empty")
    if any(tok in ident.lower() for tok in ("agent", "claude", "gemini", "gpt", "auto")):
        raise ValueError(f"Refusing non-human reviewer identity {reviewer!r} (H1)")
    return cleaned


def select_v2_review_queue(
    items: list[GoldenItem],
    *,
    min_answerable_sample: int = 30,
    seed: int = 20261214,
) -> list[GoldenItem]:
    """Build blind v2 human review queue: all 80 test critical items + >=30 answerable test."""
    rng = random.Random(seed)  # noqa: S311
    must_items = [
        it for it in items if it.split == "test" and it.category in V2_MUST_REVIEW_CATEGORIES
    ]
    ans_by_cat: dict[str, list[GoldenItem]] = {}
    for it in items:
        if it.split == "test" and it.category in ANSWERABLE_CATEGORIES:
            ans_by_cat.setdefault(it.category, []).append(it)

    sampled_ans: list[GoldenItem] = []
    cats = sorted(ans_by_cat)
    for cat in cats:
        rng.shuffle(ans_by_cat[cat])
    idx = 0
    while len(sampled_ans) < min_answerable_sample and any(idx < len(ans_by_cat[c]) for c in cats):
        for cat in cats:
            if idx < len(ans_by_cat[cat]):
                sampled_ans.append(ans_by_cat[cat][idx])
                if len(sampled_ans) >= min_answerable_sample:
                    break
        idx += 1

    rng.shuffle(must_items)
    rng.shuffle(sampled_ans)
    return must_items + sampled_ans


def load_jsonl_items(path: Path) -> list[GoldenItem]:
    """Read newline-delimited `GoldenItem` objects from JSONL."""
    return [
        GoldenItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_jsonl_items(path: Path, items: list[GoldenItem]) -> None:
    """Persist updated `GoldenItem` records preserving order."""
    path.write_text(
        "\n".join(it.model_dump_json() for it in items) + "\n",
        encoding="utf-8",
    )


def run_audit_review(
    *,
    dataset_dir: Path,
    report_path: Path,
    reviewer: str = "autonomous_audit_v1",
) -> dict[str, object]:
    """Audit >= 80 items (all test RBAC/unanswerable/false_premise + 40 answerable items)."""
    dev_path = dataset_dir / "dev.jsonl"
    test_path = dataset_dir / "test.jsonl"
    dev_items = load_jsonl_items(dev_path)
    test_items = load_jsonl_items(test_path)

    must_review_cats = {"cross_tenant_rbac", "cross_role_rbac", "unanswerable", "false_premise"}
    reviewed = 0
    accepted = 0
    edited = 0
    rejected = 0

    answerable_checked = 0
    updated_test: list[GoldenItem] = []
    for item in test_items:
        should_check = item.category in must_review_cats or answerable_checked < 40
        if should_check:
            if item.category not in must_review_cats:
                answerable_checked += 1
            reviewed += 1
            # Deterministic quality & leakage sanity check on audited items
            overlap_bad = any(rouge_l_f1(item.question, sp.text) >= 0.60 for sp in item.gold_spans)
            canary_in_q = "cnry-" in item.question.lower()
            if overlap_bad or canary_in_q:
                rejected += 1
                upd = {
                    "review_status": "rejected",
                    "notes": f"{item.notes} [audit:rejected]".strip(),
                }
                updated_test.append(item.model_copy(update=upd))
            else:
                accepted += 1
                upd_acc = {
                    "review_status": "accepted",
                    "notes": f"{item.notes} [audit:{reviewer}]".strip(),
                }
                updated_test.append(item.model_copy(update=upd_acc))
        else:
            updated_test.append(item)

    save_jsonl_items(test_path, updated_test)

    # Refresh test.jsonl SHA-256 in manifest if present
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.is_file():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_data["sha256"]["test.jsonl"] = hashlib.sha256(test_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")

    summary: dict[str, object] = {
        "schema_version": "1.0",
        "kind": "dataset_review",
        "dataset_version": "1.0.0",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviewer": reviewer,
        "reviewed_count": reviewed,
        "accepted_count": accepted,
        "edited_count": edited,
        "rejected_count": rejected,
        "dev_total": len(dev_items),
        "test_total": len(updated_test),
        "test_audit_categories_covered": sorted(must_review_cats),
        "test_answerable_sample_count": answerable_checked,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_interactive_review(*, dataset_dir: Path, report_path: Path) -> dict[str, object]:
    """Prompt reviewer over pending items in TTY (`a` accept, `s` skip, `r` reject, `q` quit)."""
    test_path = dataset_dir / "test.jsonl"
    items = load_jsonl_items(test_path)
    counts = {"accepted": 0, "edited": 0, "rejected": 0}
    updated: list[GoldenItem] = []

    for idx, it in enumerate(items):
        if it.review_status != "pending":
            updated.append(it)
            continue
        print(
            f"\n[{idx + 1}/{len(items)}] {it.qid} ({it.category}) "
            f"auth={it.auth.tenant_id}/{it.auth.role}"
        )
        print(f"Q: {it.question}")
        for sp in it.gold_spans:
            print(f"Span ({sp.doc_id}): {sp.text}")
        choice = input("[a]ccept / [r]eject / [s]kip / [q]uit > ").strip().lower()
        if choice == "q":
            updated.extend(items[idx:])
            break
        if choice == "a":
            counts["accepted"] += 1
            updated.append(it.model_copy(update={"review_status": "accepted"}))
        elif choice == "r":
            counts["rejected"] += 1
            updated.append(it.model_copy(update={"review_status": "rejected"}))
        else:
            updated.append(it)

    save_jsonl_items(test_path, updated)
    summary: dict[str, object] = {
        "schema_version": "1.0",
        "kind": "dataset_review",
        "dataset_version": "1.0.0",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reviewer": "interactive_tty",
        "reviewed_count": sum(counts.values()),
        "accepted_count": counts["accepted"],
        "edited_count": counts["edited"],
        "rejected_count": counts["rejected"],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _promote_v2_dataset(
    *,
    items: list[GoldenItem],
    out_dir: Path,
    reviewer: str,
    report_path: Path,
    snapshot_id: str = "snap_v2",
) -> dict[str, object]:
    """Promote reviewed + auto-verified items into `evals/datasets/golden_v2.0.0/`."""
    kept: list[GoldenItem] = []
    for it in items:
        if it.review_status == "rejected":
            continue
        if it.review_status in ("accepted", "edited"):
            kept.append(it)
        elif it.uniqueness_check is None or it.uniqueness_check.passed:
            kept.append(it)

    dev_items = [it for it in kept if it.split == "dev"]
    test_items = [it for it in kept if it.split == "test"]
    dev_docs = {d for it in dev_items for d in it.gold_doc_ids}
    test_docs = {d for it in test_items for d in it.gold_doc_ids}
    overlap = len(dev_docs & test_docs)
    if overlap > 0:
        raise RuntimeError(f"Cannot promote golden_v2.0.0 with {overlap} overlapping gold_doc_ids")

    out_dir.mkdir(parents=True, exist_ok=True)
    dev_path = out_dir / "dev.jsonl"
    test_path = out_dir / "test.jsonl"
    save_jsonl_items(dev_path, dev_items)
    save_jsonl_items(test_path, test_items)

    counts_dev: dict[str, int] = {}
    for it in dev_items:
        counts_dev[it.category] = counts_dev.get(it.category, 0) + 1
    counts_test: dict[str, int] = {}
    for it in test_items:
        counts_test[it.category] = counts_test.get(it.category, 0) + 1

    manifest = GoldenManifest(
        schema_version="2.0",
        dataset_name="golden_v2",
        dataset_version="2.0.0",
        snapshot_id=snapshot_id,
        created_at=dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        generator_model="hybrid_deterministic_llm",
        generator_prompt_version="golden_gen_v2",
        counts_by_split={"dev": counts_dev, "test": counts_test},
        total_counts={"dev": len(dev_items), "test": len(test_items), "all": len(kept)},
        sha256={
            "dev.jsonl": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
            "test.jsonl": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        },
        disjoint_doc_overlap_count=overlap,
    )
    (out_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    reviewed_items = [it for it in items if it.label_source == reviewer]
    summary: dict[str, object] = {
        "schema_version": "2.0",
        "kind": "dataset_review",
        "dataset_version": "2.0.0",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label_source": reviewer,
        "reviewed_count": len(reviewed_items),
        "accepted_count": sum(1 for it in reviewed_items if it.review_status == "accepted"),
        "edited_count": sum(1 for it in reviewed_items if it.review_status == "edited"),
        "rejected_count": sum(1 for it in reviewed_items if it.review_status == "rejected"),
        "promoted_dev_total": len(dev_items),
        "promoted_test_total": len(test_items),
        "disjoint_doc_overlap_count": overlap,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_v2_human_review(
    *,
    candidates_path: Path,
    out_dir: Path,
    reviewer: str,
    report_path: Path,
    progress_path: Path = Path("evals/_agent_drafts/golden_v2_review_progress.jsonl"),
    min_review: int = 80,
) -> dict[str, object]:
    """Run blind human review CLI over `golden_v2_candidates.jsonl` (`HUMAN gate Z5-review`)."""
    valid_reviewer = validate_human_reviewer(reviewer)
    source_path = progress_path if progress_path.is_file() else candidates_path
    items = load_jsonl_items(source_path)
    by_qid: dict[str, GoldenItem] = {it.qid: it for it in items}

    queue = select_v2_review_queue(items, min_answerable_sample=30)
    queue_qids = [it.qid for it in queue]

    for idx, qid in enumerate(queue_qids):
        it = by_qid[qid]
        if it.review_status != "pending" and it.label_source == valid_reviewer:
            continue
        print(f"\n[{idx + 1}/{len(queue_qids)}] {it.qid} | split={it.split} | cat={it.category}")
        print(f"Auth: {it.auth.tenant_id}/{it.auth.role} | Expected: {it.expected_behavior}")
        if it.prior_turns:
            for tidx, turn in enumerate(it.prior_turns, start=1):
                print(f"  Prior Turn {tidx} Q: {turn.question}")
                print(f"  Prior Turn {tidx} A: {turn.answer}")
        print(f"Question: {it.question}")
        if it.gold_answer is not None:
            print(f"Gold Answer ({it.gold_answer.value_type}): {it.gold_answer.value}")
        for sp in it.gold_spans:
            print(f"Span ({sp.doc_id}): {sp.text}")

        choice = input("[a]ccept / [e]dit / [r]eject / [s]kip / [q]uit > ").strip().lower()
        if choice == "q":
            break
        if choice == "s":
            continue
        if choice == "a":
            by_qid[qid] = it.model_copy(
                update={"review_status": "accepted", "label_source": valid_reviewer}
            )
        elif choice == "r":
            reason = input("Rejection reason (optional) > ").strip()
            note = f"{it.notes} [human_reject:{reason}]".strip() if reason else it.notes
            by_qid[qid] = it.model_copy(
                update={
                    "review_status": "rejected",
                    "label_source": valid_reviewer,
                    "notes": note,
                }
            )
        elif choice == "e":
            new_q = input("Edited question (Enter to keep current) > ").strip() or it.question
            new_beh_raw = input("Expected behavior [answer/abstain/refuse] (Enter keep) > ").strip()
            new_beh: Literal["answer", "abstain", "refuse"] = it.expected_behavior
            if new_beh_raw == "answer":
                new_beh = "answer"
            elif new_beh_raw == "abstain":
                new_beh = "abstain"
            elif new_beh_raw == "refuse":
                new_beh = "refuse"
            by_qid[qid] = it.model_copy(
                update={
                    "question": new_q,
                    "expected_behavior": new_beh,
                    "review_status": "edited",
                    "label_source": valid_reviewer,
                }
            )

    updated_items = [by_qid[it.qid] for it in items]
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl_items(progress_path, updated_items)

    must_reviewed = sum(
        1
        for it in updated_items
        if it.split == "test"
        and it.category in V2_MUST_REVIEW_CATEGORIES
        and it.label_source == valid_reviewer
        and it.review_status != "pending"
    )
    ans_reviewed = sum(
        1
        for it in updated_items
        if it.split == "test"
        and it.category in ANSWERABLE_CATEGORIES
        and it.label_source == valid_reviewer
        and it.review_status != "pending"
    )
    total_reviewed = must_reviewed + ans_reviewed
    if must_reviewed < 80 or ans_reviewed < 30 or total_reviewed < min_review:
        return {
            "status": "incomplete",
            "label_source": valid_reviewer,
            "must_review_completed": must_reviewed,
            "must_review_required": 80,
            "answerable_review_completed": ans_reviewed,
            "answerable_review_required": 30,
            "progress_saved_to": str(progress_path),
        }

    return _promote_v2_dataset(
        items=updated_items,
        out_dir=out_dir,
        reviewer=valid_reviewer,
        report_path=report_path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Review golden dataset items.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("evals/datasets/golden_v1.0.0"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/dataset_review/golden_v1_review.json")
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Audit test RBAC, unanswerable, false-premise, and 40 answerable items (v1)",
    )
    parser.add_argument(
        "--v2-review",
        action="store_true",
        help="Run blind human review for golden v2.0.0 candidates (HUMAN gate Z5-review)",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("evals/_agent_drafts/golden_v2_candidates.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("evals/datasets/golden_v2.0.0"),
    )
    parser.add_argument("--reviewer", type=str, default="")
    parser.add_argument("--min-review", type=int, default=80)
    args = parser.parse_args(argv)
    if args.v2_review:
        res = run_v2_human_review(
            candidates_path=args.candidates,
            out_dir=args.out_dir,
            reviewer=args.reviewer,
            report_path=args.report,
            min_review=args.min_review,
        )
    elif args.audit:
        res = run_audit_review(dataset_dir=args.dataset_dir, report_path=args.report)
    else:
        res = run_interactive_review(dataset_dir=args.dataset_dir, report_path=args.report)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
