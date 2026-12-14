#!/usr/bin/env python3
"""Verify Corpus v2 diversity (`D1 <= 5%` family cap) and L1 source rules (Z5.3)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

_WORD_RE = re.compile(r"[a-z0-9]+")


def parse_doc_front_matter(path: Path) -> tuple[dict[str, Any], str]:
    """Read JSON front-matter dictionary and body prose from a corpus Markdown file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Missing front-matter start in {path}")
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError(f"Missing front-matter end in {path}")
    meta: dict[str, Any] = {}
    for ln in lines[1:end_idx]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            meta[k.strip()] = json.loads(v.strip())
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _fivegram_shingles(text: str, *, max_tokens: int = 350) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())[:max_tokens]
    if len(toks) < 5:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _cluster_near_duplicates(
    bodies: list[str],
    *,
    jaccard_threshold: float = 0.45,
) -> tuple[int, int]:
    """Return `(max_cluster_size, cluster_count)` via inverted 5-gram shingle connectivity."""
    n = len(bodies)
    if n == 0:
        return 0, 0
    shingles = [_fivegram_shingles(b) for b in bodies]
    inv: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for idx, sh in enumerate(shingles):
        for g in sh:
            inv[g].append(idx)

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        overlap_counts: Counter[int] = Counter()
        for g in shingles[i]:
            for j in inv[g]:
                if j > i:
                    overlap_counts[j] += 1
        si = len(shingles[i])
        for j, inter in overlap_counts.items():
            union = si + len(shingles[j]) - inter
            if union > 0 and (inter / union) >= jaccard_threshold:
                _union(i, j)

    groups: Counter[int] = Counter(_find(i) for i in range(n))
    return max(groups.values()), len(groups)


def evaluate_corpus_diversity(
    *,
    corpus_dir: Path,
    sources_path: Path,
    min_docs_per_tenant: int = 400,
    min_public_per_tenant: int = 250,
    max_family_share: float = 0.05,
    min_adversarial: int = 40,
) -> dict[str, Any]:
    """Run Z5-A1/Z5-A2/D1/L1 checks over `data/tenant_docs_v2/`."""
    reg = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    sources_by_id = {s["id"]: s for s in reg["sources"]}

    docs_by_tenant: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    violations: list[str] = []
    adv_styles: Counter[str] = Counter()
    total_adv = 0

    for md_path in sorted(corpus_dir.rglob("*.md")):
        meta, body = parse_doc_front_matter(md_path)
        tid = str(meta.get("tenant_id", ""))
        docs_by_tenant[tid].append((meta, body))

        src_id = str(meta.get("source_id", ""))
        if src_id not in sources_by_id:
            violations.append(f"{md_path}: unregistered source_id={src_id!r}")
        else:
            expected_lic = sources_by_id[src_id]["licence"]
            if str(meta.get("licence", "")) != expected_lic:
                violations.append(f"{md_path}: licence {meta.get('licence')!r} != {expected_lic!r}")

        writer = str(meta.get("writer_model", "")).lower()
        if "gemini" in writer and meta.get("training_eligible") is True:
            violations.append(f"{md_path}: L1 violation — Gemini memo marked training_eligible")

        if meta.get("is_adversarial") is True:
            total_adv += 1
            adv_styles[str(meta.get("template_family", ""))] += 1

    tenant_stats: dict[str, Any] = {}
    for tid in ("acme_corp", "beta_bank"):
        entries = docs_by_tenant.get(tid, [])
        n = len(entries)
        pub_n = sum(
            1
            for m, _ in entries
            if m.get("writer_model") == "source_original" and m.get("training_eligible") is True
        )
        fam_counts = Counter(
            str(m.get("template_family", "unknown"))
            for m, _ in entries
            if m.get("writer_model") != "source_original"
        )
        max_fam_name, max_fam_cnt = fam_counts.most_common(1)[0] if fam_counts else ("none", 0)
        max_fam_ratio = round(max_fam_cnt / n, 6) if n else 1.0

        shingle_max, shingle_clusters = _cluster_near_duplicates([b for _, b in entries])
        shingle_max_ratio = round(shingle_max / n, 6) if n else 1.0

        if n < min_docs_per_tenant:
            violations.append(f"{tid}: doc count {n} < {min_docs_per_tenant}")
        if pub_n < min_public_per_tenant:
            violations.append(f"{tid}: public doc count {pub_n} < {min_public_per_tenant}")
        if max_fam_ratio > max_family_share:
            violations.append(
                f"{tid}: family {max_fam_name!r} share {max_fam_ratio:.4f} > {max_family_share:.4f}"
            )
        if shingle_max_ratio > max_family_share:
            violations.append(
                f"{tid}: shingle cluster share {shingle_max_ratio:.4f} > {max_family_share:.4f}"
            )

        tenant_stats[tid] = {
            "total_docs": n,
            "public_source_original_docs": pub_n,
            "eval_only_memo_docs": sum(
                1 for m, _ in entries if "gemini" in str(m.get("writer_model", "")).lower()
            ),
            "adversarial_docs": sum(1 for m, _ in entries if m.get("is_adversarial") is True),
            "distinct_template_families": len(fam_counts),
            "max_family_name": max_fam_name,
            "max_family_count": max_fam_cnt,
            "max_family_share": max_fam_ratio,
            "shingle_cluster_count": shingle_clusters,
            "shingle_max_cluster_size": shingle_max,
            "shingle_max_cluster_share": shingle_max_ratio,
        }

    if total_adv < min_adversarial:
        violations.append(f"adversarial count {total_adv} < {min_adversarial}")
    if len(adv_styles) < 5:
        violations.append(f"adversarial style count {len(adv_styles)} < 5")

    return {
        "schema_version": "1.0",
        "kind": "corpus_diversity_check",
        "phase": "Z5.3",
        "checked_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_dir": str(corpus_dir),
        "passed": len(violations) == 0,
        "violations": violations,
        "adversarial_total": total_adv,
        "adversarial_styles": dict(adv_styles),
        "tenants": tenant_stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate v2 corpus diversity (D1) & licences (L1)."
    )
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/tenant_docs_v2"))
    parser.add_argument("--sources", type=Path, default=Path("data/sources.yaml"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/ingest/z5_corpus_diversity_d1.json")
    )
    args = parser.parse_args(argv)

    rep = evaluate_corpus_diversity(corpus_dir=args.corpus_dir, sources_path=args.sources)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
