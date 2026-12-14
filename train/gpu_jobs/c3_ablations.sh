#!/usr/bin/env bash
# GPU Job Card: C3-ablations (Matched-init shorter ablations: correctness_only, no_abstention, no_citation_gating)
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-gdelt-c3-ablations}"

cleanup() {
  echo "[c3-ablations] Terminating Spot VM ${VM_NAME}..."
  gcloud compute instances delete "${VM_NAME}" --project="${PROJECT_ID}" --zone="${ZONE}" --quiet || true
}
trap cleanup EXIT

cat <<EOF
=== GPU JOB CARD: C3-ablations ===
VM:       ${VM_NAME} (a2-ultragpu-1g Spot A100-80GB)
Modes:    correctness_only, no_abstention, no_citation_gating (patience=2 early abort on DEV drop)
Steps:
  1. python -m train.grpo_runner --preset correctness_only
  2. python -m train.grpo_runner --preset no_abstention
  3. python -m train.grpo_runner --preset no_citation_gating
  4. Export 50 top + 20 random rollouts via train.hacking_audit -> HUMAN gate C4-hacking
EOF

gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="a2-ultragpu-1g" \
  --accelerator="type=nvidia-a100-80gb,count=1" \
  --provisioning-model="SPOT" \
  --instance-termination-action="DELETE" \
  --maintenance-policy="TERMINATE" \
  --max-run-duration="36000s" \
  --image-family="common-cu124-ubuntu-2204" \
  --image-project="deeplearning-platform-release" \
  --boot-disk-size="200GB"
