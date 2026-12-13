---
description: Stop for a human-only task and record exactly what the human must do.
---
# /human-gate <gate-id>
1. Prepare everything the human needs: exports, the CLI command, instructions, expected time.
2. Write docs/human_gates/<gate-id>.md from docs/templates/human_gate.md.
3. Update docs/progress.md "Human tasks outstanding".
4. Commit, then STOP. Do not continue the phase, do not draft labels or notes, do not simulate the human.
5. When the user says "HUMAN gate <gate-id> done": verify the committed files have
   label_source "human:<id>", run the provenance lint, then continue.
