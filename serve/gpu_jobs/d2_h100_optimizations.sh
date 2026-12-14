#!/usr/bin/env bash
# GPU Job Card: D2-h100 (Prefix Caching + Constrained Decoding + FP8 comparison on H100 Spot, <= 8h)
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-gdelt-d2-h100-opt}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
H100_SPOT_HOURLY_USD="${H100_SPOT_HOURLY_USD:-2.40}"

cleanup() {
  echo "[d2-h100] Terminating Spot VM ${VM_NAME}..."
  gcloud compute instances delete "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" --quiet || true
}
trap cleanup EXIT

cat <<EOF
=== GPU JOB CARD: D2-h100 ===
VM:       ${VM_NAME} (a3-highgpu-1g, 1x NVIDIA H100 80GB, Spot)
Zone:     ${ZONE}
Model:    ${MODEL_ID}
Budget:   ~\$${H100_SPOT_HOURLY_USD}/hr (max 4h hard timeout)
Runs:
  - Prefix cache ON vs OFF (200 DEV tasks via serve.bench)
  - Constrained JSON decoding (`xgrammar`) vs unconstrained schema validity + latency delta
  - FP8 vs BF16 quality parity gate on 200 DEV tasks (must match BF16 within 95% CI)
EOF

gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="a3-highgpu-1g" \
  --accelerator="type=nvidia-h100-80gb,count=1" \
  --provisioning-model="SPOT" \
  --instance-termination-action="DELETE" \
  --maintenance-policy="TERMINATE" \
  --max-run-duration="14400s" \
  --image-family="common-cu124-ubuntu-2204" \
  --image-project="deeplearning-platform-release" \
  --boot-disk-size="150GB"
