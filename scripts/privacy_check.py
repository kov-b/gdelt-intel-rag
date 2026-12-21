#!/usr/bin/env python3
"""Verify that no forbidden personal names or personal emails exist in repo files or git log."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

FORBIDDEN_TERMS = ("kovidh",)
ALLOWED_EMAIL_DOMAINS = frozenset(
    {
        "users.noreply.github.com",
        "example.com",
        "gdelt-intel.dev",
        "local.gdelt-intel.dev",
    }
)
# System identities that appear in git log, not personal mailboxes:
# GitHub PR merge commits use noreply@github.com; Cursor Cloud Agent commits use
# cursoragent@cursor.com. The git-log scan would otherwise fail every agent PR.
ALLOWED_SYSTEM_EMAILS = frozenset(
    {
        "noreply@github.com",
        "cursoragent@cursor.com",
    }
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
IGNORED_FILES = frozenset({"scripts/privacy_check.py"})


def _scan_text(label: str, text: str) -> list[str]:
    findings: list[str] = []
    lowered = text.lower()
    for term in FORBIDDEN_TERMS:
        if term in lowered:
            findings.append(f"{label}: contains forbidden term {term!r}")
    for match in EMAIL_RE.finditer(text):
        email = match.group(0).lower()
        domain = match.group(1).lower()
        if email in ALLOWED_SYSTEM_EMAILS:
            continue
        if domain not in ALLOWED_EMAIL_DOMAINS:
            findings.append(f"{label}: contains disallowed email {match.group(0)!r}")
    return findings


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    findings: list[str] = []

    tracked = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        text=False,
    )
    untracked = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files", "--others", "--exclude-standard", "-z"],
        text=False,
    )
    candidates = {
        p.decode("utf-8", errors="replace")
        for p in tracked.split(b"\x00") + untracked.split(b"\x00")
        if p
    }

    for rel in sorted(candidates):
        if rel in IGNORED_FILES:
            continue
        path = repo_root / rel
        if not path.is_file() or path.is_symlink():
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        findings.extend(_scan_text(rel, raw.decode("utf-8", errors="replace")))

    head_check = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_check.returncode == 0:
        git_log = subprocess.check_output(
            ["git", "-C", str(repo_root), "log", "--all", "--format=%H %an <%ae> %cn <%ce>%n%B"],
            text=True,
            errors="replace",
        )
        findings.extend(_scan_text("git-log", git_log))

    if findings:
        for item in findings:
            print(f"PRIVACY VIOLATION: {item}", file=sys.stderr)
        return 1

    print(f"Privacy check passed ({len(candidates)} candidate files scanned).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
