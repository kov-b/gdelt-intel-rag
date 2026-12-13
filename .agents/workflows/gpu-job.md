---
description: Prepare a GPU job safely - job card, cost estimate, shutdown and checkpointing - without creating resources.
---
# /gpu-job <job-id>
1. Write docs/gpu_jobs/<job-id>.md from docs/templates/gpu_job_card.md: purpose, machine type, GPU,
   region, Spot or on-demand, price per hour (from the provider's price page, with date), estimated
   hours, hard maximum hours, maximum spend, expected outputs, success and abort criteria.
2. Generate the launch script (train/ or serve/) with: a startup script that installs pinned versions,
   pulls code at a pinned commit, writes checkpoints to gs://<bucket>/<job-id>/ every N steps, resumes
   automatically from the latest checkpoint, uploads logs, and shuts the VM down on completion, on
   idle (> 20 min no GPU utilisation) and at the hard maximum wall-clock time.
3. Run a CPU-only or tiny-model dry run locally to prove the script logic.
4. PRINT the exact gcloud command for the user. Never run it.
5. After the job: record actual hours and cost (from the billing report the user provides) and the
   outcome in the job card.
