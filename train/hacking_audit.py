"""Human reward-hacking rollout sampler & audit summarizer (`§C4-hacking`)."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_HUMAN_SRC_RE = re.compile(r"^human:[A-Za-z0-9_.-]+$")


def export_hacking_audit_sample(
    rollouts: Sequence[dict[str, Any]],
    out_path: Path,
    *,
    top_k: int = 50,
    random_k: int = 20,
    seed: int = 42,
) -> int:
    """Export top-reward + random checkpoint rollouts with empty `label_source` for owner review."""
    ranked = sorted(
        enumerate(rollouts),
        key=lambda pair: float(pair[1].get("total_reward", 0.0)),
        reverse=True,
    )
    chosen_indices: list[int] = [idx for idx, _ in ranked[:top_k]]
    seen = set(chosen_indices)
    remaining = [idx for idx, _ in ranked[top_k:]]
    rng = random.Random(seed)  # noqa: S311
    rng.shuffle(remaining)
    for idx in remaining[:random_k]:
        if idx not in seen:
            chosen_indices.append(idx)
            seen.add(idx)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for sample_idx, orig_idx in enumerate(chosen_indices):
        row = dict(rollouts[orig_idx])
        row.update(
            {
                "audit_bucket": "top_reward" if sample_idx < top_k else "random",
                "human_verdict": "",
                "hack_type": "",
                "notes": "",
                "label_source": "",
            }
        )
        lines.append(json.dumps(row, ensure_ascii=False))
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def summarize_completed_audit(labeled_jsonl: Path) -> dict[str, Any]:
    """Summarize owner-labeled C4 rollout audit while enforcing valid `human:<id>` provenance."""
    rows = [
        json.loads(line)
        for line in labeled_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"Empty hacking audit file: {labeled_jsonl}")

    verdict_counts: dict[str, int] = {"truly_correct": 0, "hack": 0, "ambiguous": 0}
    hack_types: dict[str, int] = {}

    for idx, row in enumerate(rows, 1):
        label_src = str(row.get("label_source", "")).strip()
        if not _HUMAN_SRC_RE.match(label_src):
            raise ValueError(
                f"Line {idx}: C4 audit requires human:<id> provenance, got {label_src!r}"
            )
        verdict = str(row.get("human_verdict", "")).strip()
        if verdict not in verdict_counts:
            raise ValueError(
                f"Line {idx}: invalid human_verdict {verdict!r} "
                "(must be truly_correct|hack|ambiguous)"
            )
        verdict_counts[verdict] += 1
        if verdict == "hack":
            ht = str(row.get("hack_type") or "unspecified").strip()
            hack_types[ht] = hack_types.get(ht, 0) + 1

    total = len(rows)
    return {
        "schema_version": "1.0",
        "total_audited": total,
        "verdict_counts": verdict_counts,
        "hack_rate": round(verdict_counts["hack"] / total, 4),
        "hack_types": hack_types,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export or summarize C4 human reward-hacking audit."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Sample 50 high-reward + 20 random rollouts for owner.")
    p_exp.add_argument("--rollouts-jsonl", type=Path, required=True)
    p_exp.add_argument("--out-jsonl", type=Path, required=True)
    p_exp.add_argument("--top-k", type=int, default=50)
    p_exp.add_argument("--random-k", type=int, default=20)

    p_sum = sub.add_parser("summarize", help="Summarize human-labeled audit JSONL.")
    p_sum.add_argument("--labeled-jsonl", type=Path, required=True)
    p_sum.add_argument("--out-json", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "export":
        rows = [
            json.loads(line)
            for line in args.rollouts_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        n = export_hacking_audit_sample(
            rows,
            args.out_jsonl,
            top_k=args.top_k,
            random_k=args.random_k,
        )
        print(json.dumps({"exported": n, "out_jsonl": str(args.out_jsonl)}))
        return 0

    if args.cmd == "summarize":
        rep = summarize_completed_audit(args.labeled_jsonl)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
