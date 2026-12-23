#!/usr/bin/env python3
"""Lint human-evidence provenance and trace-level claims (AGENTS.md §8 H1, H2)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

_HUMAN_LABEL_SOURCE_RE = re.compile(r"^human:[A-Za-z0-9_.-]+$")
_INLINE_HUMAN_SOURCE_RE = re.compile(
    r"(?:label_source|Label Source)[\"'`:\s=]+human:[A-Za-z0-9_.-]+"
)
_HUMAN_PROVENANCE_CLAIM_RE = re.compile(
    r"\b(?:human[- ]+(?:label(?:l)?ed|labels|review(?:ed|er)?|audit(?:ed)?|"
    r"cod(?:ed|er|ing)|annotat(?:ed|or)|verified|judg(?:e|ment|ed))|"
    r"annotated by (?:a )?human|labelled by (?:a )?human)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:autonomous(?:ly)?|not human|no human|without human|rather than|withdrawn|never by|"
    r"instead of human|automated)\b",
    re.IGNORECASE,
)
_HUMAN_GATE_STATUS_DONE_RE = re.compile(r"status\s*:\s*\**\s*done\b", re.IGNORECASE)
_NON_HUMAN_REPORT_CLAIM_RE = re.compile(
    r"\b(?:human[- ]+(?:label(?:l)?ed|labels|gold|evidence|review(?:ed|er)?|audit(?:ed)?|"
    r"cod(?:ed|er|ing)|annotat(?:ed|or)|verified|judg(?:e|ment|ed))|"
    r"(?:annotated|label(?:l)?ed|verified) by (?:a )?human)\b",
    re.IGNORECASE,
)
_LOCAL_NEGATION_RE = re.compile(
    r"\b(?:not|no|non[- ]?|without|never|instead of|rather than|excluding|"
    r"neither|nor|withdrawn)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LIST_ITEM_START_RE = re.compile(r"^(?:[-*+]|\d+\.)\s+")

_SCAN_DIRS = (
    "evals/labels",
    "evals/human",
    "evals/error_analysis",
    "docs/reviews",
)


def _has_valid_human_label_source(val: Any) -> bool:
    return isinstance(val, str) and bool(_HUMAN_LABEL_SOURCE_RE.match(val.strip()))


def _claims_human_in_json(record: dict[str, Any]) -> bool:
    label_src = str(record.get("label_source", "")).strip().lower()
    if "human" in label_src and not _has_valid_human_label_source(record.get("label_source")):
        return True
    for key in ("reviewer", "coder", "annotator", "labeler", "provenance", "reviewed_by"):
        raw = record.get(key)
        if raw is None:
            continue
        low = str(raw).strip().lower()
        if "human" in low and not _NEGATION_RE.search(low):
            return True
    return False


def _lint_json_or_jsonl(path: Path, rel: str, *, require_human: bool) -> list[str]:
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")
    records: list[tuple[int, dict[str, Any]]] = []
    if path.suffix == ".jsonl":
        for idx, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}:{idx}: invalid JSONL ({exc})")
                continue
            if isinstance(obj, dict):
                records.append((idx, obj))
    else:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            return [f"{rel}: invalid JSON ({exc})"]
        if isinstance(obj, dict):
            records.append((1, obj))
        elif isinstance(obj, list):
            for idx, item in enumerate(obj, 1):
                if isinstance(item, dict):
                    records.append((idx, item))

    for line_no, rec in records:
        if require_human or _claims_human_in_json(rec):
            if not _has_valid_human_label_source(rec.get("label_source")):
                errors.append(
                    f"{rel}:{line_no}: missing required label_source 'human:<id>' "
                    f"(got {rec.get('label_source')!r})"
                )
    return errors


def _lint_csv(path: Path, rel: str, *, require_human: bool) -> list[str]:
    errors: list[str] = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    has_human_col = "label_source" in fieldnames
    for idx, row in enumerate(rows, 2):
        coder_text = " ".join(
            str(row.get(k, ""))
            for k in ("label_source", "coder", "reviewer", "annotator", "provenance")
        )
        claims_human = ("human" in coder_text.lower() and not _NEGATION_RE.search(coder_text)) or (
            require_human
        )
        if claims_human:
            if not has_human_col or not _has_valid_human_label_source(row.get("label_source")):
                errors.append(
                    f"{rel}:{idx}: CSV claims human provenance without valid "
                    "label_source 'human:<id>'"
                )
    return errors


def _lint_markdown(path: Path, rel: str, *, require_human: bool) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if _INLINE_HUMAN_SOURCE_RE.search(text):
        return []
    if require_human:
        return [f"{rel}: file under evals/human/ missing label_source 'human:<id>'"]
    for idx, line in enumerate(text.splitlines(), 1):
        if _HUMAN_PROVENANCE_CLAIM_RE.search(line) and not _NEGATION_RE.search(line):
            return [f"{rel}:{idx}: claims human provenance without label_source 'human:<id>'"]
    return []


def _lint_results_trace_levels(root: Path) -> list[str]:
    errors: list[str] = []
    results_dir = root / "evals" / "results"
    if not results_dir.is_dir():
        return errors

    for json_file in sorted(results_dir.glob("*.json")):
        rel = str(json_file.relative_to(root))
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue

        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        trace_level = str(data.get("trace_level") or meta.get("trace_level") or "").upper()
        if trace_level not in {"L3", "L4"}:
            continue

        gate_ref = (
            data.get("human_gate_record") or data.get("human_gate") or meta.get("human_gate_record")
        )
        if not isinstance(gate_ref, str) or not gate_ref.strip():
            errors.append(
                f"{rel}: claims trace_level {trace_level!r} without a linked human_gate_record"
            )
            continue

        gate_path = root / gate_ref.strip()
        if not gate_path.is_file():
            errors.append(f"{rel}: linked human_gate_record not found: {gate_ref!r}")
            continue
        gate_text = gate_path.read_text(encoding="utf-8")
        if not _HUMAN_GATE_STATUS_DONE_RE.search(gate_text):
            errors.append(f"{rel}: linked human gate {gate_ref!r} is not marked 'Status: done'")
    return errors


def _find_non_human_evidence_reports(root: Path) -> list[tuple[str, str]]:
    """Return `(rel_posix_path, basename)` for JSON reports marked `human_evidence: false`."""
    reports: list[tuple[str, str]] = []
    for base_rel in ("evals/results", "reports"):
        base_dir = root / base_rel
        if not base_dir.is_dir():
            continue
        for json_file in sorted(base_dir.rglob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
            if data.get("human_evidence") is False or meta.get("human_evidence") is False:
                reports.append((json_file.relative_to(root).as_posix(), json_file.name))
    return reports


def _iter_markdown_units(text: str) -> list[tuple[int, str]]:
    """Split Markdown into logical prose units (skipping fenced code blocks)."""
    units: list[tuple[int, str]] = []
    cur_lines: list[str] = []
    cur_start = 1
    in_fence = False
    fence_char = ""

    def _flush() -> None:
        if cur_lines:
            units.append((cur_start, " ".join(cur_lines)))
            cur_lines.clear()

    for line_no, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[0]
            if not in_fence:
                _flush()
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
                fence_char = ""
            continue
        if in_fence:
            continue
        if not stripped:
            _flush()
            continue
        if stripped.startswith("#") or stripped.startswith("|"):
            _flush()
            units.append((line_no, stripped))
            continue
        if _LIST_ITEM_START_RE.match(raw_line):
            _flush()
            cur_start = line_no
            cur_lines.append(stripped)
            continue
        if not cur_lines:
            cur_start = line_no
        cur_lines.append(stripped)

    _flush()
    return units


def _has_unnegated_human_claim(unit_text: str) -> bool:
    """Return True if any sentence makes an unnegated human-evidence/label claim."""
    for sentence in _SENTENCE_SPLIT_RE.split(unit_text):
        for match in _NON_HUMAN_REPORT_CLAIM_RE.finditer(sentence):
            prefix = sentence[: match.start()]
            if not _LOCAL_NEGATION_RE.search(prefix):
                return True
    return False


def _lint_non_human_evidence_citations(root: Path) -> list[str]:
    """Reject Markdown docs citing any `human_evidence: false` report as human-labelled."""
    non_human_reports = _find_non_human_evidence_reports(root)
    if not non_human_reports:
        return []

    patterns: list[tuple[str, re.Pattern[str]]] = [
        (
            rel_posix,
            re.compile(
                rf"(?:{re.escape(rel_posix)}"
                rf"|(?<![A-Za-z0-9_./-]){re.escape(fname)}(?![A-Za-z0-9_.-]))"
            ),
        )
        for rel_posix, fname in non_human_reports
    ]

    doc_paths: list[Path] = []
    seen: set[Path] = set()
    for p in sorted(root.glob("*.md")):
        if p.is_file() and p not in seen:
            seen.add(p)
            doc_paths.append(p)
    for d in ("docs", "evals", "reports"):
        sub = root / d
        if not sub.is_dir():
            continue
        for p in sorted(sub.rglob("*.md")):
            if p.is_file() and p not in seen:
                seen.add(p)
                doc_paths.append(p)

    errors: list[str] = []
    for doc_path in doc_paths:
        doc_rel = doc_path.relative_to(root).as_posix()
        text = doc_path.read_text(encoding="utf-8")
        for line_no, unit_text in _iter_markdown_units(text):
            for rel_posix, pat in patterns:
                if pat.search(unit_text) and _has_unnegated_human_claim(unit_text):
                    errors.append(
                        f"{doc_rel}:{line_no}: cites non-human-evidence report {rel_posix!r} "
                        "(human_evidence=false) as human-labelled"
                    )
    return errors


def lint_provenance(root: Path) -> list[str]:
    """Validate human-evidence provenance and L3/L4 gate linkage across the repository."""
    errors: list[str] = []
    for scan_rel in _SCAN_DIRS:
        scan_dir = root / scan_rel
        if not scan_dir.is_dir():
            continue
        require_human = scan_rel == "evals/human"
        for file_path in sorted(scan_dir.rglob("*")):
            if not file_path.is_file() or file_path.name in {".gitkeep", "README.md"}:
                continue
            rel = str(file_path.relative_to(root))
            suffix = file_path.suffix.lower()
            if suffix in {".json", ".jsonl"}:
                errors.extend(_lint_json_or_jsonl(file_path, rel, require_human=require_human))
            elif suffix == ".csv":
                errors.extend(_lint_csv(file_path, rel, require_human=require_human))
            elif suffix == ".md":
                errors.extend(_lint_markdown(file_path, rel, require_human=require_human))

    errors.extend(_lint_results_trace_levels(root))
    errors.extend(_lint_non_human_evidence_citations(root))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint human provenance and trace levels.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Repository root path")
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Report violations as warnings and exit 0 (non-blocking Z0 mode)",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    violations = lint_provenance(root)
    if violations:
        prefix = "WARNING" if args.warn_only else "ERROR"
        for msg in violations:
            print(f"{prefix} [provenance_lint]: {msg}", file=sys.stderr)
        return 0 if args.warn_only else 1

    print("provenance_lint passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
