# Learning Note — Phase 0: Foundation, Identity & Evidence System

## 1. Concepts in plain language
- **Immutable Auth Context (`RequestAuthContext`):**
  - *What it is:* A read-only data object holding `tenant_id`, `role`, and `user_id`, constructed exclusively after verifying a cryptographically signed JWT.
  - *Why it matters:* Prevents a user (or later, a prompt-injected LLM) from claiming another tenant's identity via a JSON body field or query parameter (`Invariant S1`).
  - *Analogy:* A tamper-proof airport boarding pass verified at the security gate — you cannot board a different flight by writing a new seat number on a sticky note.
  - *Where it lives:* `src/gdelt_intel/auth/context.py:RequestAuthContext`, `src/gdelt_intel/api/main.py:get_auth_context`.
- **Asymmetric ES256 JWTs + JWKS (`kid` lookup):**
  - *What it is:* Tokens signed with an ECDSA P-256 private key (`ES256`) and verified using the matching public key from a JSON Web Key Set (`JWKS`) selected via the `kid` header.
  - *Why it matters:* Services that only *verify* tokens (like the API or future MCP server) never need the private signing key, and rejecting non-`ES256` headers blocks `alg=none` and HMAC key-confusion attacks.
  - *Analogy:* A wax seal stamped with a private signet ring that anyone can verify against a public crest registry without being able to forge the stamp.
  - *Where it lives:* `src/gdelt_intel/auth/tokens.py:TokenVerifier.verify`.
- **Least-Privilege Database Roles (`app_reader` vs `app_maint`):**
  - *What it is:* Splitting database accounts so the API/MCP role (`app_reader`) only has read permissions and *cannot* own tables or bypass Row-Level Security (`NOBYPASSRLS`), reserving `BYPASSRLS` strictly for offline backup/snapshot scripts (`app_maint`).
  - *Why it matters:* In PostgreSQL, superusers and table owners (unless `FORCE ROW LEVEL SECURITY` is set) bypass RLS silently. Separating roles stops a misconfigured query from leaking across tenants.
  - *Analogy:* Giving a hotel guest a keycard that opens only their room, while only the offline maintenance audit key opens master storage.
  - *Where it lives:* `db/roles.sql`, `tests/integration/test_health_and_roles.py:test_postgres_roles_and_vector_extension`.
- **Async Connection Pooling & Lifespan Management:**
  - *What it is:* Opening PostgreSQL (`AsyncConnectionPool`) and Redis async clients during FastAPI startup (`lifespan`) and closing them cleanly on shutdown, with per-statement timeouts (`3000 ms`) and health-check timeouts (`1.0 s`).
  - *Why it matters:* Blocking network calls or synchronous sleeps inside `async def` freeze the entire event loop for all concurrent users.
  - *Analogy:* A restaurant kitchen with dedicated prep stations that open before service and close cleanly after, rather than rebuilding the stove for every single order.
  - *Where it lives:* `src/gdelt_intel/db/pool.py:DatabasePools`, `src/gdelt_intel/api/main.py:create_app`.
- **Zero-Fabrication Evidence Tooling (`claims.py`):**
  - *What it is:* A verification script checking every numeric claim `<display>[src:<expr>]` in Markdown against committed JSON artifacts using `Decimal` rounding (`ROUND_HALF_UP`).
  - *Why it matters:* Ensures benchmarks, engineering logs, and resume bullets can never drift from raw measurements or contain rounded-up estimates.
  - *Analogy:* Automated financial auditing where every figure in an annual report must link directly to a cell in an immutable general ledger.
  - *Where it lives:* `scripts/claims.py:verify_file`, `scripts/build_ledger.py:build_ledger`.

## 2. How it works in this repo (step-by-step data flow with file pointers)
1. **Configuration (`src/gdelt_intel/config.py:Settings`):** Loads typed settings from `.env`, wraps credentials in `SecretStr`, validates `[0, 1]` thresholds and URL schemes, and coerces empty strings to `None`.
2. **Startup (`src/gdelt_intel/api/main.py:create_app`):** FastAPI's `lifespan` configures `structlog` JSON logging (`src/gdelt_intel/logging.py`), ensures local ES256 `.secrets/` keys exist in `local`/`ci` mode, loads `TokenVerifier`, opens `DatabasePools`, and initializes `redis.asyncio.Redis`.
3. **Health Check (`GET /health`):** Runs Postgres `SELECT 1` and Redis `PING` concurrently via `asyncio.gather` with `1.0 s` `asyncio.timeout` guards; returns `200` when both succeed or `503` without exposing connection strings.
4. **Identity Check (`GET /whoami`):** `get_auth_context` parses `Authorization: Bearer <token>`, delegates to `TokenVerifier.verify()`, and returns `{tenant_id, role, user_id}` ignoring any query or JSON body fields.

## 3. Parameters we chose and why
| Parameter | Value | Alternatives | Measured effect (src-tagged) |
|---|---|---|---|
| JWT Algorithm | `ES256` (P-256 + `kid`) | `HS256` symmetric, `RS256` | Compact tokens; prevents key-confusion (`8/8` security tests pass; `/whoami` 34.88 ms [src:reports/env/phase0_smoke.json#whoami_latency_ms]) |
| Postgres Image | `pgvector/pgvector:pg18` | `pg17` fallback | Runs on `arm64` in 30.12 [src:reports/env/phase0_container_stats.json#containers[0].mem_mib] MiB idle RAM |
| Redis Memory Policy | `128mb` + `allkeys-lru` | Unbounded RAM | Runs in 9.76 [src:reports/env/phase0_container_stats.json#containers[1].mem_mib] MiB idle RAM |
| Health Probe Timeout | `1.0 s` | Default OS TCP timeout (`~75 s`) | Fast `503` degradation when Redis is unreachable (`test_health_returns_503_when_redis_unreachable`) |
| Coverage Gate | `85%` minimum (`--cov-fail-under=85`) | No coverage gate | Enforced on every check; achieved 94.02% [src:reports/env/phase0_test_summary.json#coverage_ratio] across 39 [src:reports/env/phase0_test_summary.json#tests_passed] tests |

## 4. Worked example with our data (inputs → intermediate values → output)
- **Input token minting:** `uv run python scripts/mint_token.py --tenant acme_corp --role analyst --user alice --aud api`
- **JWT Header & Claims:** `{"alg": "ES256", "kid": "<16-hex-sha256>"}` + `{"iss": "https://auth.local.gdelt-intel.dev", "aud": "api://gdelt-intel", "sub": "alice", "tenant_id": "acme_corp", "role": "analyst", "iat": ..., "nbf": ..., "exp": ...}`
- **Verification:** `TokenVerifier.verify()` confirms `alg == "ES256"`, looks up the EC public key via `kid`, checks signature/issuer/audience/time bounds, and constructs `RequestAuthContext(tenant_id="acme_corp", role="analyst", user_id="alice")`.
- **Output:** `GET /whoami` returns HTTP 200 [src:reports/env/phase0_smoke.json#whoami_auth_status_code] with `{"tenant_id": "acme_corp", "role": "analyst", "user_id": "alice"}` in 34.88 ms [src:reports/env/phase0_smoke.json#whoami_latency_ms], even if `?tenant_id=beta_bank` is supplied in the URL.

## 5. Formulas (if any), each with a worked numeric example
- **Claim rounding & percentage scaling (`scripts/claims.py:verify_file`):**
  - Formula for `%` display when stored value $v$ satisfies $|v| \le 1$:
    $$\text{expected} = \text{round}_{\text{HALF\_UP}}(v \times 100,\ d)$$
    where $d$ is the number of decimal places displayed.
  - Worked example: stored `coverage_ratio = 0.9402`, displayed `94.02%` ($d = 2$):
    $0.9402 \times 100 = 94.02 \to \text{rounded to } 2 \text{ decimals} = 94.02 = \text{displayed } 94.02$.

## 6. Pitfalls hit or avoided
1. **Inline backticks mask claims:** Wrapping a number like `30.12` in backticks before `[src:...]` causes `claims.py` to treat it as inline code and skip verification. Always write claimed numbers un-backticked in prose/tables.
2. **PostgreSQL 18 Docker `PGDATA` path:** Mounting at `/var/lib/postgresql/data` fails to persist `pg18` data cleanly because `pg18` uses `/var/lib/postgresql/18/docker` under `/var/lib/postgresql`.
3. **JSON array indices in `claims.py`:** `[^\]]+` stops prematurely at `[0]`; matching `(?:[^\[\]]|\[\d+\])+` fixes indexed paths.
4. **CI environment leakage into unit tests:** `APP_ENV=ci` in GitHub Actions overrode `Settings(_env_file=None)` defaults until `test_config.py` explicitly cleared `APP_ENV` via `monkeypatch.delenv`.

## 7. How to explain it in an interview (60 seconds + a whiteboard sketch described in words)
- **Whiteboard sketch:** Draw four vertical boxes left-to-right: *Client (JWT)* → *FastAPI Gateway (`TokenVerifier` → frozen `RequestAuthContext`)* → *Async Pools (`app_reader` vs `app_writer`)* → *Postgres 18 + Redis 7*. Below that, draw a side loop from *JSON Reports* → *`claims.py` + CI* → *Markdown Docs*.
- **60-second explanation:** "In Phase 0, before writing any RAG or LLM logic, I locked down two invariants: identity and evidence. Every request arrives with an ES256 JWT; the gateway validates `alg`, `kid`, `iss`, `aud`, `exp`, and `nbf` into a frozen `RequestAuthContext`, ignoring any tenant fields in request bodies. On the database side, I separated six least-privilege Postgres roles so `app_reader` has no table ownership and cannot bypass Row-Level Security. Finally, I wrote `claims.py` and a SHA-pinned GitHub Actions pipeline so every metric in docs and logs is machine-verified against immutable JSON outputs."

## 8. Self-check questions (5) with answers
1. **Why must `tenant_id` never come from the request body or LLM arguments?**
   - *Answer:* Both request bodies and LLM outputs are untrusted input; reading `tenant_id` from them allows horizontal privilege escalation (confused deputy) if a caller spoofs a body field or an injected document manipulates the model.
2. **What happens to an `asyncio` FastAPI server if one handler calls `time.sleep(2)` or synchronous `psycopg`?**
   - *Answer:* It blocks the single event-loop thread, stalling every concurrent request (including `/health` probes) for the duration of that call.
3. **Why does `db/roles.sql` separate `app_reader` (`NOBYPASSRLS`) from `app_maint` (`BYPASSRLS`)?**
   - *Answer:* Offline snapshot scripts (`pg_dump`) need `BYPASSRLS` to export RLS-protected tables consistently, whereas the live API/MCP `app_reader` role must never bypass RLS policies even if a SQL `WHERE` clause is omitted.
4. **How does `TokenVerifier` defeat `alg=none` and HS256 public-key confusion attacks?**
   - *Answer:* It inspects the unverified JWT header first and rejects anything other than `ES256`, requires a matching `kid` in the EC JWKS, and passes `algorithms=["ES256"]` with strict `require` claim enforcement to `jwt.decode`.
5. **How does `scripts/claims.py` verify `94.02% [src:reports/env/phase0_test_summary.json#coverage_ratio]`?**
   - *Answer:* It parses unit `%` with stored fraction `0.9402`, multiplies by `100` to `94.02`, rounds with `ROUND_HALF_UP` to 2 decimal places (`94.02`), and asserts exact equality with the displayed `94.02`.

## 9. Further reading (official docs, specs and papers only)
- FastAPI Lifespan Events & Async Concurrency: https://fastapi.tiangolo.com/advanced/events/
- `psycopg` 3 Async & Connection Pools: https://www.psycopg.org/psycopg3/docs/advanced/async.html
- RFC 7515 / RFC 7517 / RFC 8725 (JSON Web Signature, JWKS, JWT Best Current Practices)
- PostgreSQL 18 Row Security Policies & Roles: https://www.postgresql.org/docs/current/ddl-rowsecurity.html
- `pgvector` Docker Hub & README: https://github.com/pgvector/pgvector
