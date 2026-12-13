# Deployment Runbook — `gdelt-intel-rag`

## 1. Local Docker Compose Deployment (Phases 0–7)

1. **Start infrastructure services (`postgres`, `redis`, optional `--profile observability`):**
   ```bash
   docker compose up -d --wait
   ```
2. **Initialize PostgreSQL least-privilege roles (fresh instance only):**
   ```bash
   bash db/init_db.sh
   ```
3. **Apply idempotent SQL migrations (`0001` through latest) cleanly to live & eval DBs:**
   ```bash
   uv run python -m gdelt_intel.db.migrate --target both
   ```
4. **Verify static checks, unit + integration + security tests (`>= 85%` coverage):**
   ```bash
   make check
   ```
5. **Start Stateless MCP Tool Server (`port 8001`) and API Gateway (`port 8000`):**
   ```bash
   uv run uvicorn gdelt_intel.mcp_server.app:create_default_mcp_app --factory --host 127.0.0.1 --port 8001
   uv run uvicorn gdelt_intel.api.main:app --host 127.0.0.1 --port 8000
   ```
6. **Post-deploy smoke verification:**
   - `GET http://127.0.0.1:8000/health` returns `200` (`postgres: ok`, `redis: ok`).
   - `GET http://127.0.0.1:8001/health` returns `200` (`stateless: true`).
   - Run `PYTHONPATH=. uv run python scripts/verify_audit_chain.py` confirming `intact: true`.

## 2. Cloud Deployment (Phase 8 Extension)
Terraform IaC (`infra/terraform/`) and multi-stage Cloud Run deployments (`api`, `mcp`, `ingest` jobs, Secret Manager, Workload Identity Federation) extend this runbook in Phase 8 (`v1.0`).
