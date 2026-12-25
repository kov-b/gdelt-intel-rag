# Opt-in scale-to-zero Cloud Run L4 GPU service for OpenAI-compatible vLLM/SGLang serving (§D3).
# Guarded by `var.enable_self_hosted_gpu` (default false) so zero billable GPU resources are provisioned by default.

resource "google_service_account" "gpu_serving" {
  count        = var.enable_self_hosted_gpu ? 1 : 0
  project      = var.project_id
  account_id   = "${var.name_prefix}-gpu-sa"
  display_name = "GDELT Intel Self-Hosted L4 GPU Serving SA"
}

resource "google_project_iam_member" "gpu_log_writer" {
  count   = var.enable_self_hosted_gpu ? 1 : 0
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.gpu_serving[0].email}"
}

resource "google_project_iam_member" "gpu_metric_writer" {
  count   = var.enable_self_hosted_gpu ? 1 : 0
  project = var.project_id
  role    = "roles/monitoring.metricWriter"
  member  = "serviceAccount:${google_service_account.gpu_serving[0].email}"
}

resource "google_service_account_iam_member" "deployer_act_as_gpu" {
  count              = var.enable_self_hosted_gpu ? 1 : 0
  service_account_id = google_service_account.gpu_serving[0].name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_cloud_run_v2_service" "gpu_serving" {
  count               = var.enable_self_hosted_gpu ? 1 : 0
  project             = var.project_id
  name                = "${var.name_prefix}-gpu-serving"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_INTERNAL_ONLY"
  deletion_protection = false

  template {
    service_account                  = google_service_account.gpu_serving[0].email
    timeout                          = "120s"
    max_instance_request_concurrency = 16
    gpu_zonal_redundancy_disabled    = true

    scaling {
      min_instance_count = 0
      max_instance_count = var.gpu_max_instances
    }

    node_selector {
      accelerator = "nvidia-l4"
    }

    dynamic "vpc_access" {
      for_each = var.enable_direct_vpc_egress ? [1] : []
      content {
        network_interfaces {
          network    = google_compute_network.main[0].name
          subnetwork = google_compute_subnetwork.run[0].name
        }
        egress = "PRIVATE_RANGES_ONLY"
      }
    }

    containers {
      image = var.gpu_image_uri

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu              = "8"
          memory           = "32Gi"
          "nvidia.com/gpu" = "1"
        }
      }

      startup_probe {
        http_get {
          path = "/health"
          port = 8080
        }
        initial_delay_seconds = 30
        period_seconds        = 20
        failure_threshold     = 30
      }

      liveness_probe {
        http_get {
          path = "/health"
          port = 8080
        }
        period_seconds = 30
      }

      env {
        name  = "MODEL_ID"
        value = var.gpu_model_id
      }
      env {
        name  = "VLLM_ENABLE_PREFIX_CACHING"
        value = "1"
      }
      env {
        name  = "MAX_MODEL_LEN"
        value = "8192"
      }
    }
  }
}

# Restrict invocation strictly to the API gateway service account (zero allUsers exposure).
resource "google_cloud_run_v2_service_iam_member" "gpu_invoker_api" {
  count    = var.enable_self_hosted_gpu ? 1 : 0
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.gpu_serving[0].name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.api.email}"
}
