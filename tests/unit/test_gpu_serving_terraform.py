"""Static guardrail invariants for opt-in scale-to-zero Cloud Run L4 GPU Terraform (§D3)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

TF_DIR = Path(__file__).resolve().parents[2] / "infra" / "terraform"


@pytest.mark.unit
def test_gpu_serving_terraform_defaults_and_invariants() -> None:
    """`gpu_serving.tf` must default off, scale to zero (`min = 0`), and deny public ingress."""
    vars_tf = (TF_DIR / "variables.tf").read_text(encoding="utf-8")
    gpu_tf = (TF_DIR / "gpu_serving.tf").read_text(encoding="utf-8")
    iam_tf = (TF_DIR / "iam.tf").read_text(encoding="utf-8")

    # Default off (`$0` unless explicitly enabled)
    assert re.search(
        r'variable\s+"enable_self_hosted_gpu"[\s\S]*?default\s*=\s*false',
        vars_tf,
    )
    assert re.search(
        r'variable\s+"llm_provider"[\s\S]*?"cascade"',
        vars_tf,
    )

    # Strict scale-to-zero & L4 GPU hardware invariants
    assert "min_instance_count = 0" in gpu_tf
    assert 'accelerator = "nvidia-l4"' in gpu_tf
    assert '"nvidia.com/gpu" = "1"' in gpu_tf
    assert 'ingress             = "INGRESS_TRAFFIC_INTERNAL_ONLY"' in gpu_tf
    assert not re.search(r'member\s*=\s*"allUsers"', gpu_tf)
    assert 'role     = "roles/run.invoker"' in gpu_tf
    assert 'member   = "serviceAccount:${google_service_account.api.email}"' in gpu_tf

    # Vertex IAM grant remains enabled when `llm_provider` is `cascade`
    assert 'contains(["vertex", "cascade"], var.llm_provider)' in iam_tf
