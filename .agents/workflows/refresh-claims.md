---
description: Rebuild the metrics ledger and re-verify every claim in the docs.
---
# /refresh-claims
1. `uv run python scripts/build_ledger.py`
2. `uv run python scripts/claims.py verify README.md BENCHMARKS.md docs/*.md docs/**/*.md`
3. `uv run python scripts/claims.py lint README.md BENCHMARKS.md docs/resume_bullets.md docs/interview_defense.md`
4. If docs/resume_bullets.md verifies: `uv run python scripts/claims.py strip docs/resume_bullets.md > docs/resume_bullets_clean.md`
5. Report any mismatch; never "fix" a mismatch by editing the JSON.
