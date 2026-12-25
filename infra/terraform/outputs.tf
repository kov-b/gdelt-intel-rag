output "api_service_url" {
  description = "Public Cloud Run URL for gdelt-intel API Gateway."
  value       = google_cloud_run_v2_service.api.uri
}

output "api_health_url" {
  description = "Health check endpoint URL for deployed gdelt-intel API."
  value       = "${google_cloud_run_v2_service.api.uri}/health"
}

output "api_version_url" {
  description = "Parity verification /version endpoint URL for deployed gdelt-intel API."
  value       = "${google_cloud_run_v2_service.api.uri}/version"
}

output "mcp_internal_url" {
  description = "Internal-only Cloud Run URL for gdelt-intel MCP server (IAM + internal ingress)."
  value       = google_cloud_run_v2_service.mcp.uri
}

output "artifact_registry_repository" {
  description = "Artifact Registry repository URI for Docker images."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.app.repository_id}"
}

output "workload_identity_provider" {
  description = "WIF provider resource name for GitHub Actions deploy.yml (`WIF_PROVIDER`)."
  value       = google_iam_workload_identity_pool_provider.github_oidc.name
}

output "deployer_service_account" {
  description = "Deployer service account email for GitHub Actions (`WIF_SERVICE_ACCOUNT`)."
  value       = google_service_account.deployer.email
}

output "gpu_serving_internal_url" {
  description = "Internal-only Cloud Run L4 GPU vLLM URL (empty unless `enable_self_hosted_gpu = true`)."
  value       = var.enable_self_hosted_gpu ? google_cloud_run_v2_service.gpu_serving[0].uri : ""
}

output "cloudsql_private_ip" {
  description = "Private VPC IP of optional Cloud SQL PostgreSQL instance (empty when db_provider != 'cloudsql')."
  value       = var.db_provider == "cloudsql" ? google_sql_database_instance.postgres[0].private_ip_address : ""
}

output "redis_host" {
  description = "Private VPC IP of optional Memorystore Redis instance (empty when cache_provider != 'memorystore')."
  value       = var.cache_provider == "memorystore" ? google_redis_instance.cache[0].host : ""
}

output "redis_port" {
  description = "Port of optional Memorystore Redis instance (0 when cache_provider != 'memorystore')."
  value       = var.cache_provider == "memorystore" ? google_redis_instance.cache[0].port : 0
}

output "redis_auth_string" {
  description = "AUTH token of optional Memorystore Redis instance."
  value       = var.cache_provider == "memorystore" ? google_redis_instance.cache[0].auth_string : ""
  sensitive   = true
}
