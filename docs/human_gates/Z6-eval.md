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
- **Status:** waiting
