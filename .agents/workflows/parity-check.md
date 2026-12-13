---
description: Verify the benchmarked configuration equals the deployed configuration.
---
# /parity-check
1. Compute config_hash from src/gdelt_intel/config_hash.py for the current settings.
2. Read config_hash from the latest results JSON for each version being claimed.
3. If a deployment exists, GET <url>/version and compare.
4. Write reports/parity/parity_<ts>.json (kind "parity_check") with all three hashes and the verdict.
5. If any mismatch: stop and report which settings differ (diff the canonical config dicts).
