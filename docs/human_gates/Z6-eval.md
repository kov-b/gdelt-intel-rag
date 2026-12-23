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
- **Status:** waiting
