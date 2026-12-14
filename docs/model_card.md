# Model Card — `gdelt-intel-qwen3-8b-grpo` (`Phase C`)

- **Model ID (Planned HF Adapter Release `C6`):** `gdelt-intel-qwen3-8b-grpo` (LoRA adapter + merged weights pending `HUMAN gate C-gpu`)
- **Base Model:** `Qwen/Qwen3-8B`
- **Licence:** `Apache-2.0`
- **Base Knowledge Cutoff:** `2026-03` (strictly earlier than `snap_train_v2` `2026-10-30..2026-11-12`, `dev` `2026-11-14..2026-12-03`, `test` `2026-12-04..2026-12-13`, and `live-202651` `>= 2026-12-14`)

## Prompt & Chat Template Parity
- Uses `serve/prompt_prefix.py:build_prefix_cached_messages` with the invariant `DEFAULT_SERVING_SYSTEM_PROMPT` first, retrieved chunks sorted canonically by `(doc_id, chunk_id)`, and strict JSON output `{answer, citations, abstained}`.

## Data & Provenance (`L1`)
- **Training Split (`5,000` tasks):** Generated exclusively from `snap_train_v2` (`GDELT 2.0` `CC0-1.0`, Federal Register `17 U.S.C. § 105`, World Bank `CC-BY-4.0`). Verified `gemini_hits = 0`, `canary_context_hits = 0`, `non_train_snapshots = 0` (`reports/rl/c_l1_train_audit.json`).
- **Gemini Exclusion:** Zero Gemini-authored outputs exist in `train` or optional `C1` SFT rejection samples (`train/sft_rejection.py` raises `ValueError` on `"gemini"`).

## Training Recipe (`train/config.py`)
- **Method:** Single-GPU LoRA GRPO (`TRL GRPOTrainer` + `PEFT LoraConfig`)
- **LoRA:** `r = 32`, `alpha = 64`, `dropout = 0.05`, attention + MLP projections (`q,k,v,o,gate,up,down`)
- **GRPO:** `group_size = 8`, `kl_beta = 0.04`, `lr = 5e-6`, `max_prompt_length = 3072`, `max_completion_length = 512`, `max_steps = 600`, checkpoint every `50` steps, Spot hard cap `<= $230.00`
- **Ablations Prepared:** `full`, `correctness_only`, `no_abstention`, `no_citation_gating`

## Status, Compute & Limitations
- **Current Status:** Offline precheck complete (`$0`); Spot A100-80GB `C0` pilot, `C2` main run, `C3` ablations, `C4` human rollout audit, and `C5` post-cutoff `TEST` comparison await [`docs/human_gates/C-gpu.md`](human_gates/C-gpu.md).
- **Fairness & Evaluation Policy:** `C5` (`train/eval_compare.py`) compares base, SFT, GRPO checkpoints (selected strictly on `dev`), and hosted baselines at identical context parity with paired bootstrap CIs—never claiming to "beat Gemini".
