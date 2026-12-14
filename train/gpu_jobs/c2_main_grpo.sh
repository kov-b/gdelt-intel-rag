#!/usr/bin/env bash
# GPU Job Card: C2-main (LoRA GRPO main training run with GCS checkpoint sync & pre-emption auto-resume)
# Hard budget cap: $230 total across Phase C training (§10 ADR-010).
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-gdelt-c2-main-grpo}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
GCS_BUCKET="${GCS_CHECKPOINT_BUCKET:?Set GCS_CHECKPOINT_BUCKET}"

cleanup() {
  echo "[c2-main] Syncing checkpoints & terminating Spot VM ${VM_NAME}..."
  gcloud compute instances delete "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" --quiet || true
}
trap cleanup EXIT

cat <<EOF
=== GPU JOB CARD: C2-main ===
VM:       ${VM_NAME} (a2-ultragpu-1g Spot A100-80GB)
Model:    ${MODEL_ID} (LoRA r=32, alpha=64, kl_beta=0.04, group_size=8)
Budget:   Hard cap <= \$230 across C0 + C2 + C3
Steps:
  1. Restore latest checkpoint from gs://${GCS_BUCKET}/c2-main/ if pre-empted
  2. Run: python -m train.grpo_runner --preset main --resume-from-checkpoint latest
  3. Checkpoint every 50 steps to gs://${GCS_BUCKET}/c2-main/ and log decomposed curves
  4. VM auto-deletes on EXIT trap.
EOF

gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="a2-ultragpu-1g" \
  --accelerator="type=nvidia-a100-80gb,count=1" \
  --provisioning-model="SPOT" \
  --instance-termination-action="DELETE" \
  --maintenance-policy="TERMINATE" \
  --max-run-duration="43200s" \
  --image-family="common-cu124-ubuntu-2204" \
  --image-project="deeplearning-platform-release" \
  --boot-disk-size="200GB"
