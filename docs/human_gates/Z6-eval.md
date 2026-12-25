# HUMAN gate Z6-eval — Blind Judge Labelling, Cohen's Kappa & Open-Coding Taxonomy

- **Phase / step:** `Z6.2` (`Z6-labels`, `Z6-kappa`) & `Z6.5` (`Z6-coding`) (`docs/PROJECT_SPEC_V2.md §Z6`, `AGENTS.md §8 H1`, `H2`)
- **Why a human must do this:** Under `AGENTS.md §8 H1`, judge validation labels, inter-annotator Cohen's kappa, and failure-analysis coding notes must originate from humans (`label_source: "human:<id>"`). Autonomous labels are rejected by `scripts/provenance_lint.py`, `evals/label_cli.py --v2-summarize`, and `evals/export_error_analysis.py --v2-summarize-csv`.
- **Prerequisite:** Complete [`docs/human_gates/Z5-review.md`](Z5-review.md) to promote `evals/datasets/golden_v2.0.0/` and run a fresh DEV evaluation pass (`--per-query-dev`).
- **Exact Commands Ready (`$0` Tooling Verified):**
  1. **`Z6-labels` & `Z6-kappa` (150 blind items + 50 second-annotator subset, `qid`-disjoint `tune` / `held_out`):**
     ```bash
     .venv/bin/python -m evals.label_cli --v2-export \
       --per-query-dev evals/results/<v2_dev>.per_query.jsonl \
       --labels evals/labels/faithfulness_v2_dev_150.jsonl \
       --sample-size 150 --kappa-size 50
     ```
     Owner fills `gold_faithful` (`true`/`false`) + `label_source: "human:<your-id>"` on all `150` rows. Second reviewer fills `second_gold_faithful` + `second_label_source: "human:<reviewer-id>"` on the `50` rows with `in_kappa_subset: true`. Then run:
     ```bash
     .venv/bin/python -m evals.label_cli --v2-summarize \
       --labels evals/labels/faithfulness_v2_dev_150.jsonl \
       --report reports/judge_validation/faithfulness_v2.json
     ```
  2. **`Z6-coding` (100 blind DEV traces -> owner notes -> axial taxonomy):**
     ```bash
     .venv/bin/python -m evals.export_error_analysis --v2-blind-export \
       --per-query-dev evals/results/<v2_dev>.per_query.jsonl \
       --out-dir evals/human/error_analysis_v2 --limit 100
     ```
     Owner fills `first_failure_note`, `axial_group`, and `label_source: "human:<your-id>"` in `evals/human/error_analysis_v2/coding_sheet.csv`. Then run:
     ```bash
     .venv/bin/python -m evals.export_error_analysis \
       --v2-summarize-csv evals/human/error_analysis_v2/coding_sheet.csv \
       --summary-md evals/error_analysis/v2/taxonomy_v2.md
     ```
  3. Update `Status:` below to `done (<YYYY-MM-DD>, <your-id>)` once completed.
- **Blocker (2026-12-21):** Fresh golden `v2.0.0` DEV per-query output was not generated. `snap_v2` was rebuilt locally from public GDELT at `$0`, but `LLM_MODEL` / `GEMINI_API_KEY` are unset, so `evals.run_eval` stops at `build_llm_client`. There is no `$0` FakeLLM golden-v2 production-config path. Existing `evals/results/per_query/v2.0_z3_dev__2026-12-14T02-50-31Z.jsonl` is an offline v1 DEV run and is not a valid Z6 input. Labels, kappa, and 100-trace coding were therefore not fabricated.
- **Local prerequisites for the fresh v2 DEV eval (run on the owner machine):**
  1. LLM credentials in `.env` (copy `.env.example` first if `.env` is missing). Pick `LLM_MODEL` from the provider's current model list (see `config/pricing.yaml`):
     ```bash
     LLM_PROVIDER=gemini
     GEMINI_API_KEY=<your Gemini API key>
     LLM_MODEL=<current Gemini model id>
     ```
  2. Start Postgres and check the `snap_v2` dump (`data/snapshots/*.dump` is gitignored, so it only exists locally):
     ```bash
     make up
     shasum -a 256 data/snapshots/snap_v2.dump
     # expect 53fbba5a7f61daf391a90875a23769818d7a5bc4b88d3a378c4528be9b5d7bc3 (data/snapshots/snap_v2.manifest.json)
     ```
  3. If the dump is missing or the hash differs, rebuild `snap_v2` from public GDELT at `$0` (this also recreates the `gdelt_rag_v2` database):
     ```bash
     uv run python scripts/build_v2_snapshots.py --skip-train
     ```
     If the dump is present but the `gdelt_rag_v2` database is not, restore it into the compose Postgres:
     ```bash
     docker exec -i -e PGPASSWORD="${APP_OWNER_PASSWORD}" gdelt-intel-postgres \
       pg_restore -U app_owner -d gdelt_rag_v2 --no-owner --no-comments --role=app_owner \
       < data/snapshots/snap_v2.dump
     ```
  4. Point the eval at `snap_v2` for this run: `EVAL_DATABASE_URL=postgresql://app_reader:<reader password>@localhost:5432/gdelt_rag_v2`.
- **Judge calibration note (`DEV-008`, 2026-12-22):** Because the production `v0.2c` DEV run abstains on `114/150` rows (leaving only `36` judged rows), faithfulness judge calibration (`Z6-labels` / `Z6-kappa`) uses a separate `v0.2c` DEV run with abstention disabled (`--judge-calibration-mode`, `allow_abstention=False`, PostgreSQL RLS enabled), saved under `evals/results/judge_calibration/` and excluded from `evals/results/index.json` (`150/150` judged: `138` True / `12` False, `0/14` RBAC leaks, `\$0.1828`). Only `12` judge-`False` rows appear, so the TNR confidence interval will be wide. For `Z6-kappa`, the `50` `in_kappa_subset` rows are stratified by judge verdict (`6` judge-`False` + `44` judge-`True`, chosen at random within each group with fixed seed `42` via `--kappa-false-target 6 --seed 42`); the `75`/`75` `tune`/`held_out` split, `judge_pred: null`, production defaults (`allow_abstention=True`), real `v0.2c` DEV results, and `Z6-coding` error-analysis sheets remain unchanged.
- **Reference-labeller note (`DEV-009`, 2026-12-22):** The user chose to have Claude label the `150` Z6 faithfulness rows instead of a person (`label_source: "claude"` in `evals/labels/faithfulness_v2_dev_150.jsonl`). These labels are not human evidence. Summary results built with `evals.label_cli --v2-summarize --allow-llm-labels` are written to `evals/results/faithfulness_v2_claude_ref.json` (`human_evidence: false`) and reported as agreement with Claude as a reference labeller rather than as TPR/TNR against human gold. The `50` `in_kappa_subset` rows still need an independent human second labeller (`human:<id>`), so kappa is not yet reported and this gate remains `waiting`.

## LLM Reference Agreement Results (Not Human Evidence)

All numbers below measure **LLM reference agreement only — not human evidence and not human-gold TPR/TNR**. Reproduce them with:

```bash
.venv/bin/python scripts/summarize_z6_llm_reference.py
```

Machine-readable outputs: `evals/results/faithfulness_v2_claude_ref.json` (`human_evidence: false`) and `evals/results/faithfulness_v2_llm_majority_ref.json` (`human_evidence: false`).

### Small-Sample Warning

The number of unfaithful examples in every reference view below is small: **`10`** vs Claude (all `150` rows), **`7`** by 3-model majority on the `14` disagreement rows, and **`11`** by implied 3-model majority across all `150` rows. Because of these small denominators, negative-class agreement estimates carry wide 95% Wilson confidence intervals and should be interpreted qualitatively alongside the specific missed row IDs.

### 1. Judge vs Claude — All `150` Rows (LLM Reference Agreement, Not Human Evidence)

| Metric (LLM Reference Agreement) | Value | 95% Wilson CI |
|---|---:|---:|
| Overall agreement (`n=150`) | `136/150` (`90.67%`) | `[84.94%, 94.36%]` |
| `tune` agreement (`n=75`) | `67/75` (`89.33%`) | `[80.34%, 94.50%]` |
| `held_out` agreement (`n=75`) | `69/75` (`92.00%`) | `[83.63%, 96.28%]` |
| Unfaithful caught vs Claude (`n=10`, small sample) | `4/10` (`40.00%`) | `[16.82%, 68.73%]` |
| Unfaithful missed vs Claude (`n=10`, small sample) | `6/10` (`60.00%`) | — |
| False alarms on Claude-faithful rows | `8` | — |

- **Caught unfaithful (`4`):** `lbl_v2_045`, `lbl_v2_079`, `lbl_v2_111`, `lbl_v2_146`
- **Missed unfaithful (`6`):** `lbl_v2_015` (`dev_metrics_004`, `tune`), `lbl_v2_040` (`dev_temporal_003`, `tune`), `lbl_v2_046` (`dev_timeline_003`, `held_out`), `lbl_v2_048` (`dev_falseprem_002`, `tune`), `lbl_v2_049` (`dev_temporal_011`, `held_out`), `lbl_v2_067` (`dev_temporal_015`, `tune`)
- **False alarms vs Claude (`8`):** `lbl_v2_068`, `lbl_v2_081`, `lbl_v2_087`, `lbl_v2_091`, `lbl_v2_097`, `lbl_v2_135`, `lbl_v2_139`, `lbl_v2_148`

### 2. Judge vs 3-Model Majority (`gemini-3.1-flash-lite`, `claude`, `gpt-6`) — `14` Disagreement Rows (LLM Reference Agreement, Not Human Evidence)

`gpt-6` reviewed the `14` disagreement rows blind (`evals/labels/faithfulness_v2_disagreements_gpt6.jsonl`, `label_source: "gpt-6"`, `human_evidence: false`), siding with the Gemini judge on **`9/14` (`64.29%`)** and with Claude on **`5/14` (`35.71%`)**.

| Metric (LLM Reference Agreement) | Value | 95% Wilson CI |
|---|---:|---:|
| Disagreement-set agreement with 3-model majority (`n=14`) | `9/14` (`64.29%`) | `[38.76%, 83.66%]` |
| Unfaithful caught vs 3-model majority (`n=7`, small sample) | `5/7` (`71.43%`) | `[35.89%, 91.78%]` |
| Unfaithful missed vs 3-model majority (`n=7`, small sample) | `2/7` (`28.57%`) | — |
| False alarms on majority-faithful disagreement rows | `3/7` | — |

- **Caught unfaithful (`5`):** `lbl_v2_068`, `lbl_v2_087`, `lbl_v2_097`, `lbl_v2_135`, `lbl_v2_148`
- **Missed unfaithful (`2`):** `lbl_v2_015` (`dev_metrics_004`, `tune`), `lbl_v2_046` (`dev_timeline_003`, `held_out`)
- **False alarms (`3`):** `lbl_v2_081` (`dev_multihop_002`, `held_out`), `lbl_v2_091` (`dev_docfact_018`, `tune`), `lbl_v2_139` (`dev_metrics_001`, `tune`)

### 3. Implied Full `150`-Row 3-Model Majority (LLM Reference Agreement, Not Human Evidence)

Because the judge and Claude agreed on `136/150` rows (fixing 2-of-3 votes on those rows regardless of `gpt-6`), combining those `136` rows with the `14` `gpt-6`-tiebroken rows yields: `145/150` (`96.67%`, 95% CI `[92.43%, 98.57%]`) agreement, `9/11` (`81.82%`, 95% CI `[52.30%, 94.86%]`) majority-unfaithful rows caught (small sample: `n=11`), `2/11` missed (`lbl_v2_015`, `lbl_v2_046`), and `3` majority-faithful false alarms (`lbl_v2_081`, `lbl_v2_091`, `lbl_v2_139`). **Caveat:** the Gemini judge is one of the three voters and `gpt-6` only reviewed the `14` disagreements, so this figure is not independent human validation.

## 50-Row 3-Reviewer Human Consensus (`human:kov`, 2026-12-25)

All `50` stratified `in_kappa_subset` rows (`21` `tune`, `29` `held_out`) were reviewed blind by 3 humans using an offline review sheet (`judge_pred: null`, no Claude/GPT labels shown) and merged into a final human consensus (`evals/labels/faithfulness_v2_human_50.jsonl`, `label_source: "human:kov"`). Reproduce the summary with:

```bash
.venv/bin/python scripts/summarize_z6_human_50.py
```

Machine-readable output: `reports/judge_validation/faithfulness_v2_human_50.json` (`human_evidence: true`, `label_source: "human:kov"`). Separate pre-consensus per-rater lists were not retained, so inter-annotator Cohen's kappa remains `null`.

| Split (`n = 50` blind subset) | Agreement | TPR (faithful kept, 95% Wilson CI) | TNR (unfaithful caught, 95% Wilson CI) |
| --- | ---: | ---: | ---: |
| Overall vs Gemini judge (`n =` 50[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.n]) | 42[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.agree] / 50[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.n] (84.0%[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.agreement_rate]) | 90.91%[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.tpr] ([78.84%[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.tpr_ci95[0]], 96.41%[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.tpr_ci95[1]]]) | 33.33%[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.tnr] ([9.68%[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.tnr_ci95[0]], 70.00%[src:reports/judge_validation/faithfulness_v2_human_50.json#overall.tnr_ci95[1]]]) |
| `tune` (`n =` 21[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.n]) | 19[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.agree] / 21[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.n] (90.48%[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.agreement_rate]) | 90.0%[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.tpr] ([69.90%[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.tpr_ci95[0]], 97.21%[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.tpr_ci95[1]]]) | 100.0%[src:reports/judge_validation/faithfulness_v2_human_50.json#tune.tnr] (`1/1`, wide CI) |
| `held_out` (`n =` 29[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.n]) | 23[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.agree] / 29[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.n] (79.31%[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.agreement_rate]) | 91.67%[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.tpr] ([74.15%[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.tpr_ci95[0]], 97.68%[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.tpr_ci95[1]]]) | 20.0%[src:reports/judge_validation/faithfulness_v2_human_50.json#held_out.tnr] (`1/5`, wide CI) |
| Human consensus vs Claude (`n =` 50[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.n]) | 47[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.agree] / 50[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.n] (94.0%[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.agreement_rate]) | 100.0%[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.tpr] (`44/44`) | 50.0%[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.tnr] (`3/6`, [18.76%[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.tnr_ci95[0]], 81.24%[src:reports/judge_validation/faithfulness_v2_human_50.json#human_vs_claude_50.tnr_ci95[1]]]) |

- **Key Failure Mode Exposed Only by Humans:** On 3[src:reports/judge_validation/faithfulness_v2_human_50.json#error_breakdown.missed_by_both_judge_and_claude_count] `false_premise` rows (`lbl_v2_036`, `lbl_v2_055`, `lbl_v2_105`), the answer falsely claimed the provided documents *"only"* discussed one topic while ignoring other chunks present in context (e.g., Warsaw CEE or Antwerp/Suez/Rotterdam). Both the Gemini judge and Claude marked all `3` as faithful (`true`), dragging Gemini judge human-gold `TNR` down to `33.33%` (`2/6`, catching `lbl_v2_045` and `lbl_v2_146`, missing `lbl_v2_036`, `lbl_v2_046`, `lbl_v2_055`, `lbl_v2_105`; `4` judge false alarms: `lbl_v2_068`, `lbl_v2_081`, `lbl_v2_087`, `lbl_v2_148`). This directly motivates a `faithfulness_v3` judge prompt update targeting false-exclusivity claims.

## Still Open (Why Status Remains `waiting`)

- Remaining `100` of `150` Z6 faithfulness calibration rows do not yet have human labels (`50`-row stratified human consensus completed above).
- Separate pre-consensus per-rater human lists were not retained on the `50` `in_kappa_subset` rows, so Cohen's kappa has not been computed.
- The `100` `Z6-coding` error-analysis traces (`evals/human/error_analysis_v2/`) are not yet coded by a human.

- **Status:** waiting
