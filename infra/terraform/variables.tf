variable "project_id" {
  description = "GCP Project ID hosting gdelt-intel-rag."
  type        = string
}

variable "region" {
  description = "GCP region for Cloud Run, Artifact Registry, Secret Manager, and VPC."
  type        = string
  default     = "us-central1"
}

variable "name_prefix" {
  description = "Resource prefix applied to Cloud Run services, jobs, and service accounts."
  type        = string
  default     = "gdelt-intel"
}

variable "github_repository" {
  description = "GitHub repository allowed to impersonate deployer-sa via WIF (owner/repo)."
  type        = string
  default     = "kov-b/gdelt-intel-rag"
}

variable "image_uri" {
  description = "Immutable container image URI (tag or @sha256 digest) built from the repo Dockerfile."
  type        = string
}

variable "db_provider" {
  description = "PostgreSQL provider mode: 'external' (free-tier Neon/Supabase + Secret Manager) or 'cloudsql'."
  type        = string
  default     = "external"

  validation {
    condition     = contains(["external", "cloudsql"], var.db_provider)
    error_message = "db_provider must be 'external' or 'cloudsql'."
  }
}

variable "cache_provider" {
  description = "Redis cache mode: 'none', 'external' (Upstash via Secret Manager), or 'memorystore'."
  type        = string
  default     = "external"

  validation {
    condition     = contains(["none", "external", "memorystore"], var.cache_provider)
    error_message = "cache_provider must be 'none', 'external', or 'memorystore'."
  }
}

variable "enable_bigquery" {
  description = "Provision optional partitioned/clustered BigQuery dataset & table."
  type        = bool
  default     = false
}

variable "enable_direct_vpc_egress" {
  description = "Attach Direct VPC egress to api and mcp Cloud Run services."
  type        = bool
  default     = true
}

variable "llm_provider" {
  description = "Primary LLM backend provider ('vertex', 'gemini', 'self_hosted', or 'cascade')."
  type        = string
  default     = "vertex"

  validation {
    condition     = contains(["vertex", "gemini", "self_hosted", "cascade"], var.llm_provider)
    error_message = "llm_provider must be 'vertex', 'gemini', 'self_hosted', or 'cascade'."
  }
}

variable "vertex_location" {
  description = "Vertex AI endpoint location ('global' required for gemini-3.5-flash-lite / gemini-3.1-flash-lite)."
  type        = string
  default     = "global"
}

variable "llm_model" {
  description = "Primary Gemini generation model ID."
  type        = string
  default     = "gemini-3.5-flash-lite"
}

variable "abstain_rerank_threshold" {
  description = "Deterministic cross-encoder abstention probability threshold (calibrated for MiniLM-L-12-v2 in Z3.4)."
  type        = string
  default     = "0.000254"
}

variable "citation_drop_policy" {
  description = "Citation adequacy drop policy ('keep_supported' or 'legacy_ratio')."
  type        = string
  default     = "keep_supported"
}

variable "enable_cloud_nat" {
  description = "Provision Cloud Router + Cloud NAT (~$32/mo + $0.045/GB) so ALL_TRAFFIC Direct VPC egress can reach public endpoints; keep false ($0/mo) with PRIVATE_RANGES_ONLY."
  type        = bool
  default     = false
}

variable "api_daily_request_cap" {
  description = "Public demo global daily request cap (0 = disabled)."
  type        = number
  default     = 500
}

variable "api_tenant_rate_limit_per_min" {
  description = "Per-tenant request rate limit per minute on public API."
  type        = number
  default     = 30
}

variable "demo_identities_only" {
  description = "Restrict /query and /stream to built-in demo tenants only."
  type        = bool
  default     = true
}

variable "retention_days" {
  description = "GDELT event-card rolling retention window in days (14 days fits Neon 1 GB free tier)."
  type        = number
  default     = 14
}

variable "db_storage_limit_mb" {
  description = "PostgreSQL storage ceiling in MB before pruning oldest GDELT cards (1024 MB for Neon free tier)."
  type        = number
  default     = 1024
}

variable "db_storage_alarm_pct" {
  description = "Percentage of db_storage_limit_mb that triggers warning log & oldest GDELT card pruning."
  type        = number
  default     = 80
}

variable "db_deletion_protection" {
  description = "Prevent accidental Cloud SQL instance deletion (true by default for production; set false for ephemeral smoke/destroy drills)."
  type        = bool
  default     = true
}

variable "semantic_cache_enabled" {
  description = "Enable Redis semantic answer cache (defaults false to match v2.5 sealed eval config_hash parity while Redis still backs rate limiting & /health)."
  type        = bool
  default     = false
}

variable "semantic_cache_threshold" {
  description = "Semantic cache float16 cosine similarity cutoff from Phase 6 tuning."
  type        = string
  default     = "0.98"
}

variable "api_concurrency" {
  description = "Maximum concurrent requests per Cloud Run api container (sized from Phase 6 load tests)."
  type        = number
  default     = 10
}

variable "monthly_budget_usd" {
  description = "Monthly GCP billing budget cap in USD."
  type        = number
  default     = 15
}

variable "billing_account_id" {
  description = "Optional GCP Billing Account ID (creates budget alert when non-empty)."
  type        = string
  default     = ""
}

variable "alert_notification_channels" {
  description = "List of Cloud Monitoring notification channel resource names."
  type        = list(string)
  default     = []
}

variable "enable_self_hosted_gpu" {
  description = "Opt-in toggle to provision a scale-to-zero Cloud Run L4 GPU serving endpoint (§D3)."
  type        = bool
  default     = false
}

variable "gpu_image_uri" {
  description = "Immutable container image URI for self-hosted vLLM/SGLang L4 GPU Cloud Run service."
  type        = string
  default     = ""
}

variable "gpu_model_id" {
  description = "Open-weight model ID served by the self-hosted GPU endpoint (pre-quantized FP8 avoids 16Gi tmpfs OOM and halves Cloud Run cold-start weight download)."
  type        = string
  default     = "Qwen/Qwen3-8B-FP8"
}

variable "gpu_max_instances" {
  description = "Maximum active Cloud Run L4 GPU instances (min_instance_count is pinned to 0)."
  type        = number
  default     = 1

  validation {
    condition     = var.gpu_max_instances >= 1 && var.gpu_max_instances <= 2
    error_message = "gpu_max_instances must be between 1 and 2 to cap burst GPU spend."
  }
}
