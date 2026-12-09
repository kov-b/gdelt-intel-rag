# Data Card — `gdelt-intel-rag`

## 1. Sources & Provenance

| Source | Type | Provenance / URL | Retrieval Date | Usage & Terms |
|---|---|---|---|---|
| **GDELT 2.0 Events & Mentions** | Public global event feed | `http://data.gdeltproject.org/gdeltv2/lastupdate.txt` | 2026-12-09 (live 15-min slots) | Open GDELT Project dataset; attribution via `SOURCEURL` domain and `GLOBALEVENTID`. Article bodies are **never scraped**. |
| **GDELT 2.0 GKG 2.1 (optional)** | Public knowledge graph | `http://data.gdeltproject.org/gdeltv2/` (`.gkg.csv.zip`) | 2026-12-09 (when `INGEST_WITH_GKG=true`) | Optional URL join for `<PAGE_TITLE>` metadata from `V2ExtrasXML`. |
| **CAMEO Event Codebook** | Reference lookup | `https://www.gdeltproject.org/data/lookups/CAMEO.eventcodes.txt` | 2026-12-09 | Maps 310 CAMEO event codes and 20 root codes (`01`–`20`) to descriptions. |
| **FIPS 10-4 Country Lookup** | Reference lookup | `https://www.gdeltproject.org/data/lookups/FIPS.country.txt` | 2026-12-09 | Maps `ActionGeo_CountryCode` FIPS 10-4 codes (`UK`, `GM`, `CH`, `RS`, etc.) to ISO 3166-1 alpha-2 (`GB`, `DE`, `CN`, `RU`). |
| **CAMEO Country Lookup** | Reference lookup | `https://www.gdeltproject.org/data/lookups/CAMEO.country.txt` | 2026-12-09 | Maps 3-letter CAMEO actor country codes to ISO 3166-1 alpha-2. |
| **Synthetic Tenant Corpus** | Private demo fixtures | Generated deterministically via `scripts/generate_tenant_docs.py` (`data/tenant_docs/`) | 2026-12-09 | Frozen synthetic documents for `acme_corp`, `beta_bank`, and `test_adversarial` security testing. Contains **zero real customer or personal data**. |

## 2. Geographic & Event Coding Rules
- **FIPS 10-4 vs ISO 3166-1 alpha-2:** GDELT `ActionGeo_CountryCode` uses FIPS 10-4 two-letter codes (`UK` = United Kingdom, `GM` = Germany, `CH` = China, `SZ` = Switzerland, `RS` = Russia), whereas actor country codes (`Actor1CountryCode`, `Actor2CountryCode`) use CAMEO 3-letter codes (`GBR`, `DEU`, `CHN`, `CHE`, `RUS`, `ROM`). All stored country filters normalize to **ISO 3166-1 alpha-2**.
- **Untrusted text:** Fields derived from external news headlines, actor names, or poisoned adversarial fixtures are flagged `untrusted_text=true`.

## 3. Synthetic Tenant Corpus & Canaries (populated in Step 1.6)
- `acme_corp`: global manufacturer persona (`public`, `analyst`, `restricted` briefs, supplier-risk notes, escalation policies, restricted board memos).
- `beta_bank`: retail/commercial bank persona (`public`, `analyst`, `restricted` country-risk notes, compliance policies, restricted sanctions/credit memos).
- `test_adversarial`: poisoned prompt-injection fixtures (`is_adversarial=true`), isolated from normal demo answers.
- Every `restricted` document embeds a deterministic canary token (`CNRY-<tenant>-<8 hex>`) and a code-inserted unique fact sentence recorded in `data/tenant_docs/manifest.json` for zero-leakage testing.

## 4. Known Biases & Limitations
- GDELT automated event extraction over-represents English-language and major wire media and can emit duplicate rows for the same event across outlets (mitigated via two-stage `GLOBALEVENTID` + content SHA-256 deduplication and country-stratified slot caps).
- Event cards summarize structured fields rather than full article journalism.
