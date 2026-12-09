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
