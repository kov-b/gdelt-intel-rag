#!/usr/bin/env bash
# GPU Job Card: D1-l4 (vLLM vs SGLang, BF16 vs FP8 on 1x NVIDIA L4 Spot VM)
# Cost guard: hard MAX_RUNTIME_HOURS=2 + EXIT self-delete trap (~$0.25-$0.45/hr Spot L4).
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-gdelt-d1-l4-bench}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B}"
L4_SPOT_HOURLY_USD="${L4_SPOT_HOURLY_USD:-0.32}"

cleanup() {
  echo "[d1-l4] Terminating Spot VM ${VM_NAME}..."
  gcloud compute instances delete "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" --quiet || true
}
trap cleanup EXIT

cat <<EOF
=== GPU JOB CARD: D1-l4 ===
VM:       ${VM_NAME} (g2-standard-8, 1x NVIDIA L4 24GB, Spot)
Zone:     ${ZONE}
Model:    ${MODEL_ID}
Budget:   ~\$${L4_SPOT_HOURLY_USD}/hr (max 2h hard timeout)
Steps:
  1. Launch Spot VM with Deep Learning VM image + Docker
  2. Serve vLLM (BF16 & FP8) on :8000 with --enable-prefix-caching
  3. Run: python -m serve.bench --base-url http://127.0.0.1:8000 --model ${MODEL_ID} --engine vllm --precision bf16 --gpu-hourly-usd ${L4_SPOT_HOURLY_USD} --out-json reports/serving/d1_vllm_bf16.json
  4. Serve SGLang (BF16 & FP8) on :8000 and run serve.bench --engine sglang
  5. VM auto-deletes on EXIT trap.
EOF

gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="g2-standard-8" \
  --accelerator="type=nvidia-l4,count=1" \
  --provisioning-model="SPOT" \
  --instance-termination-action="DELETE" \
  --maintenance-policy="TERMINATE" \
  --max-run-duration="7200s" \
  --image-family="ubuntu-accelerator-2404-amd64-with-nvidia-580" \
  --image-project="ubuntu-os-accelerator-images" \
  --boot-disk-size="100GB"

echo "[d1-l4] Spot VM provisioned. Execute SSH benchmark steps or inspect serial output; cleanup trap armed."
