#!/usr/bin/env bash
# GPU Job Card: C0-pilot (30-step LoRA GRPO timing pilot on 1x Spot A100-80GB, <= 2h)
# Cost guard: --max-run-duration=7200s + EXIT delete trap (~$2.10/hr all-in Spot).
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-gdelt-c0-pilot-grpo}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
A100_SPOT_HOURLY_USD="${A100_SPOT_HOURLY_USD:-2.10}"

cleanup() {
  echo "[c0-pilot] Terminating Spot VM ${VM_NAME}..."
  gcloud compute instances delete "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" --quiet || true
}
trap cleanup EXIT

cat <<EOF
=== GPU JOB CARD: C0-pilot ===
VM:       ${VM_NAME} (a2-ultragpu-1g, 1x NVIDIA A100 80GB, Spot)
Zone:     ${ZONE}
Model:    ${MODEL_ID}
Budget:   ~\$${A100_SPOT_HOURLY_USD}/hr (max 2h hard timeout, <= \$5 pilot cap)
Steps:
  1. Verify L1 train hygiene: python -m train.grpo_runner --dry-run-sim
  2. Run 30 GRPO pilot steps: python -m train.grpo_runner --preset pilot
  3. Record measured s/step, tokens/step, peak VRAM, and evaluate forecast_pilot_cost (<= \$230 cap)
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
  --max-run-duration="7200s" \
  --image-family="common-cu124-ubuntu-2204" \
  --image-project="deeplearning-platform-release" \
  --boot-disk-size="150GB"
