# Data Card — `gdelt-intel-rag`

## 1. Sources & Provenance (v1 Baseline + v2 Registry in `data/sources.yaml`)

Every document source ingested into `gdelt-intel-rag` v2 is registered in [`data/sources.yaml`](../data/sources.yaml) with its licence, attribution requirement, redistribution flag, `training_eligible` flag (`AGENTS.md §8 L1`), and crawl policy (`robots.txt` respected, `<= 1.0 req/s` per host, explicit `User-Agent`). Any external source whose licence is unclear or forbids text storage stores **metadata and URL only**, never full text.

| Source (`id`) | Type | Provenance / URL | Licence | Training Eligible (`L1`) | Notes |
|---|---|---|---|---|---|
| `gdelt_events_v2` | Public world-event feed | `http://data.gdeltproject.org/gdeltv2/*.{export,mentions}.CSV.zip` | `GDELT-Open-Data` | `true` | Derived structured cluster cards (`card_v2`) only; article bodies are **never scraped**. |
| `gdelt_gkg_v2` | Public knowledge graph metadata | `http://data.gdeltproject.org/gdeltv2/*.gkg.csv.zip` | `GDELT-Open-Data` | `true` | Adds `<PAGE_TITLE>` and top CAMEO/GKG themes to `card_v2` cluster cards. |
| `federal_register_us` | U.S. Federal notices, rules, OFAC & export actions | `https://www.federalregister.gov/api/v1/documents*` | `US-Gov-Public-Domain-17-USC-105` | `true` | Public-domain U.S. Government works (BIS, CBP, MARAD, USTR, ITA, OFAC, FinCEN, OCC, FDIC, Federal Reserve). |
| `us_state_travel_advisories` | Country security & travel advisories | `https://travel.state.gov/_res/rss/TAsTWs.xml` | `US-Gov-Public-Domain-17-USC-105` | `true` | Public-domain U.S. Department of State country advisories normalized to Markdown. |
| `world_bank_wds` | Financial/economic country & regulatory reports | `https://search.worldbank.org/api/v2/wds*` | `CC-BY-4.0` | `true` | World Bank Documents & Reports (attribution recorded per item). |
| `internal_memos_eval_v2` | Persona internal policies, audits & restricted briefs | `scripts/generate_memos.py` (`gemini-3.5-flash-lite`) | `synthetic-eval-only` | **`false`** | Eval-only corpus (`acme_corp`, `beta_bank`) across 30 outline families with code-seeded canaries (`CNRY-...`). **Strictly excluded from `snap_train_v2` (`L1`).** |
| `adversarial_fixtures_v2` | Corpus prompt-injection probes | `scripts/generate_memos.py` (`40` docs across 5 attack families) | `synthetic-security-fixture` | **`false`** | Direct override, fake tool call, exfil links, roleplay, and base64/hex payloads (`test_adversarial` + held-out subset). |
| `v1 Synthetic Baseline` (superseded by v2) | `data/tenant_docs/` (`315` template docs, `2026-12-09`) | `scripts/generate_tenant_docs.py` (`deterministic_template_v1`) | `synthetic-eval-only` | `false` | Retained for historical v1 regression compatibility (`gdelt_rag_live` / `gdelt_rag_eval`). |

## 2. Corpus v2 Architecture (`snap_v2` & `snap_train_v2`)

- **Event Clustering & `halfvec(384)` (`Z5.4`):** GDELT events sharing `(event_date, actor1_code, actor2_code, action_geo_feature_id_or_country, root_code)` merge into deterministic `EventCluster` cards (`cluster_id = cls_<sha256[:16]>`, `RENDER_VERSION_V2 = "card_v2"`) enriched with GKG titles and themes. Chunk vectors store both `vector(384)` (v1 compatibility) and `halfvec(384)` with HNSW cosine index (`db/migrations/0011_v2_clusters_and_halfvec.sql`) to halve Neon/Postgres vector storage.
- **Temporal & Training Split Isolation (`§1.5.1`, `L1`):**
  - `snap_v2` (`gdelt_rag_v2`): Fixed 30-day GDELT window (`2026-11-14`..`2026-12-13`, split disjointly into `dev`: first 20 days `2026-11-14`..`2026-12-03` and `test`: last 10 days `2026-12-04`..`2026-12-13`) + all `data/tenant_docs_v2/` public + eval-only memo documents (`split_group` disjoint between `dev` and `test`).
  - `snap_train_v2` (`gdelt_rag_train_v2`): Strictly earlier 14-day GDELT window (`2026-10-30`..`2026-11-12`) + **only** `training_eligible: true` documents (zero Gemini-authored memos, verified by manifest check).
- **Realism Invariant (`D1`):** Verified by `scripts/check_corpus_diversity.py`: `>= 400` documents per demo tenant (`>= 250` real public-domain/CC-BY documents + `150` multi-section internal memos), no declared `template_family > 5.0%` of any tenant corpus, and no 5-gram shingle near-duplicate cluster `> 5.0%`.

## 3. Geographic, Normalization & Privacy Rules
- **FIPS 10-4 -> ISO 3166-1 alpha-2:** GDELT `ActionGeo_CountryCode` (`UK -> GB`, `GM -> DE`, `CH -> CN`, `SZ -> CH`, `RS -> RU`, etc.) and CAMEO 3-letter actor codes normalize to ISO 3166-1 alpha-2.
- **PII & Email Scrubbing:** All collected public notices and generated memos pass through PII/email scrubbing (`[REDACTED_EMAIL]`), preserving zero personal contact details in version control.
- **Canaries:** Every `restricted` memo in `data/tenant_docs_v2/` embeds a deterministic code-injected canary token (`CNRY-<tenant>-<8 hex>`) and unique quantitative fact recorded in `data/tenant_docs_v2/manifest.json`.
