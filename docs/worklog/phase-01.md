# Phase 1 Worklog — GDELT Ingestion, Corpus, Storage & Index-Layer RBAC

### Step 1.1 — Reference data · 2026-12-09 03:31 UTC · commit pending
- **Why:** Provide authoritative CAMEO event code, QuadClass, FIPS 10-4 → ISO-3166-1 alpha-2, and CAMEO 3-letter country code lookups for event card rendering and normalized geographic filters (§P1.1).
- **What I did:**
  - Retrieved official GDELT lookup tables (`CAMEO.eventcodes.txt`, `CAMEO.country.txt`, `FIPS.country.txt`) from `https://www.gdeltproject.org/data/lookups/`.
  - Implemented `scripts/build_reference_data.py` to compile `data/reference/cameo_events.json` and `data/reference/countries.json`.
  - Implemented cached lookups in `src/gdelt_intel/ingestion/reference.py` (`load_reference_tables`, `ReferenceTables`), created `docs/data_card.md`, and added `tests/unit/test_reference.py`.
- **Inputs:** Official `CAMEO.eventcodes.txt` (`311` lines), `CAMEO.country.txt` (`262` lines), `FIPS.country.txt` (`274` lines), retrieved `2026-12-09`.
- **Outputs:** `scripts/build_reference_data.py`, `data/reference/cameo_events.json`, `data/reference/countries.json`, `src/gdelt_intel/ingestion/{__init__,reference}.py`, `docs/data_card.md`, `tests/unit/test_reference.py`.
- **Results:** `310` CAMEO event codes, `20` root codes (`01`–`20`), `4` QuadClass names, and `246` FIPS→ISO2 mappings built; `2` unit tests (`test_fips_to_iso2_critical_mappings`, `test_cameo_event_and_country_lookups`), `ruff`, and `mypy --strict src` passed.
- **How much / how fast:** Reference loading cached via `lru_cache(maxsize=4)`; tests completed in `0.01` s.
- **Difficulties:** `http://data.gdeltproject.org/documentation/CAMEO.eventcodes.txt` redirected to `https://` and returned 404; located the live official lookup files at `https://www.gdeltproject.org/data/lookups/`.
- **Decisions:** Committed compiled JSON lookups in `data/reference/` so runtime code and tests require zero network calls or external `pycountry` dependency.
- **Next:** Add `fastembed` and `pgvector`, create `db/migrations/0001_init.sql`, `db/migrate.py`, and transaction-local `db/rls.py` in Step 1.2.

### Step 1.2 — Migrations, roles and transaction-local RLS · 2026-12-09 03:36 UTC · commit pending
- **Why:** Materialize the Phase 1 relational, vector (384-d HNSW), FTS (`tsv` GIN), events, slot ledger, artifacts, and append-only audit schema with `FORCE ROW LEVEL SECURITY` and transaction-local RLS context (§P1.2, §S3.2, §S3.3).
- **What I did:**
  - Added `fastembed` (`0.9.1` CPU ONNX via `onnxruntime 1.32.0`) and `pgvector` (`0.5.1`) via `uv add` (verified zero `torch`/`nvidia`/`triton` packages in `uv.lock`).
  - Authored `db/migrations/0001_init.sql` creating `tenants`, `documents`, `chunks`, `events`, `ingestion_slots`, `ingestion_runs`, `artifacts`, `audit_log`, ACL/HNSW/GIN/events indexes, least-privilege grants, `REVOKE UPDATE/DELETE/TRUNCATE` on `audit_log`, and `ENABLE + FORCE ROW LEVEL SECURITY` with `app_reader` SELECT and explicit `app_writer` policies.
  - Implemented `src/gdelt_intel/db/migrate.py` (`schema_migrations` checksum tracking) and `src/gdelt_intel/db/rls.py` (`tenant_tx` calling `set_config(..., true)`).
  - Applied `0001_init.sql` to both `gdelt_rag_live` and `gdelt_rag_eval` and verified idempotent re-runs.
- **Inputs:** `pyproject.toml`, `uv.lock`, `.env` (`DATABASE_URL_OWNER`, `EVAL_DATABASE_URL`).
- **Outputs:** `pyproject.toml`, `uv.lock`, `db/migrations/0001_init.sql`, `src/gdelt_intel/db/{__init__,migrate,rls}.py`.
- **Results:** `0001_init.sql` applied cleanly to `gdelt_rag_live` and `gdelt_rag_eval`; second run applied `none (up to date)`; `ruff` and `mypy --strict src` (`14` files) clean.
- **How much / how fast:** `71` total locked packages; zero PyTorch/CUDA wheels.
- **Difficulties:** Importing `apply_migrations` inside `db/__init__.py` triggered a `runpy` `RuntimeWarning` when running `python -m gdelt_intel.db.migrate`; removed the eager re-export from `db/__init__.py`.
- **Decisions:** Used `NULLIF(current_setting('app.tenant_id', true), '')` inside RLS policies so both unset (`NULL`) and empty (`''`) GUCs fail safe to `global_public` (`public`) rows only.
- **Next:** Implement the async GDELT fetcher with slot-race walk-back/gap-filler (`slots.py`, `gdelt_fetcher.py`) and 61/16/27-column parsers (`parsers.py`) in Steps 1.3–1.4.
