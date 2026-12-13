---
description: Estimate and record the cost of a planned evaluation, deployment or job.
---
# /cost-check <item>
1. List every billable component (API tokens, GPU hours, Cloud Run seconds, storage, egress).
2. Price each from config/pricing.yaml (add missing prices with source URL and date).
3. Write reports/cost/<item>_<ts>.json (kind "cost_estimate") with low/high estimates.
4. Compare with the remaining budget in docs/progress.md; if the high estimate exceeds 25% of the
   remaining credit, stop and ask the user.
