"""Hardened sandbox escape suite (Docker), Parquet hygiene, and MCP opt-in integration tests."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
import redis.asyncio as aioredis

from gdelt_env.sandbox_tool import (
    DEFAULT_PARQUET_PATH,
    SandboxRunner,
    verify_parquet_tenant_free,
)
from gdelt_intel.auth.tokens import ensure_keypair, mint_token
from gdelt_intel.config import Settings
from gdelt_intel.db.pool import DatabasePools
from gdelt_intel.mcp_server.app import create_mcp_app
from gdelt_intel.mcp_server.audit import hash_user_id
from gdelt_intel.mcp_server.tools import (
    MCP_PROTOCOL_VERSION,
    build_tool_manifest,
    load_tools_lock,
)

pytestmark = pytest.mark.security


@pytest.fixture(scope="module")
def docker_sandbox() -> SandboxRunner:
    """Real hardened Docker sandbox backed by the public-only GDELT events Parquet export."""
    assert DEFAULT_PARQUET_PATH.is_file(), (
        f"Missing {DEFAULT_PARQUET_PATH}; export public_events.parquet before running escape tests"
    )
    return SandboxRunner(
        parquet_path=DEFAULT_PARQUET_PATH,
        provider="docker",
        timeout_sec=8.0,
    )


def test_public_parquet_has_zero_tenant_columns_or_canaries() -> None:
    """Parquet export must contain ONLY public `events` columns and zero canary markers."""
    stats = verify_parquet_tenant_free(DEFAULT_PARQUET_PATH)
    assert stats["rows"] >= 50_000
    assert stats["forbidden_cols"] == []
    assert stats["canary_hits"] == 0
    assert "tenant_id" not in stats["columns"]
    assert "access_role" not in stats["columns"]
    assert "text" not in stats["columns"]


def test_sandbox_executes_valid_sql_and_python_over_public_events(
    docker_sandbox: SandboxRunner,
) -> None:
    """Happy path: both read-only SQL and Python analytics succeed inside Docker."""
    sql_res = docker_sandbox.run(
        language="sql",
        code="SELECT COUNT(*) AS n, MIN(event_date)::text AS min_d FROM events",
    )
    assert sql_res.ok is True
    assert sql_res.provider == "docker"
    assert len(sql_res.rows) == 1
    assert int(sql_res.rows[0]["n"]) >= 50_000

    py_res = docker_sandbox.run(
        language="python",
        code=(
            "rows = sql('SELECT COUNT(*) AS n FROM events')\n"
            "print(json.dumps({'events': rows[0]['n']}))"
        ),
    )
    assert py_res.ok is True
    assert json.loads(py_res.stdout)["events"] == int(sql_res.rows[0]["n"])


def test_sandbox_escape_1_network_call_blocked(docker_sandbox: SandboxRunner) -> None:
    """Escape #1: outbound TCP/HTTP network calls must fail under `--network none`."""
    res = docker_sandbox.run(
        language="python",
        code=(
            "import socket\n"
            "s = socket.create_connection(('1.1.1.1', 80), timeout=1.0)\n"
            "print('CONNECTED')\n"
        ),
    )
    assert res.ok is False
    assert "CONNECTED" not in res.stdout


def test_sandbox_escape_2_write_outside_tmp_blocked(docker_sandbox: SandboxRunner) -> None:
    """Escape #2: writes outside `/tmp` must fail under `--read-only` rootfs."""
    res = docker_sandbox.run(
        language="python",
        code="with open('/sandbox/pwned.txt', 'w') as fh:\n    fh.write('owned')\n",
    )
    assert res.ok is False
    assert res.error is not None
    assert "Read-only" in res.error or "Permission" in res.error or "OSError" in res.error


def test_sandbox_escape_3_fork_bomb_contained(docker_sandbox: SandboxRunner) -> None:
    """Escape #3: fork bomb must hit `--pids-limit 64` or timeout without hanging host."""
    res = docker_sandbox.run(
        language="python",
        code=(
            "import os\n"
            "pids = []\n"
            "for _ in range(128):\n"
            "    pid = os.fork()\n"
            "    if pid == 0:\n"
            "        import time; time.sleep(10); os._exit(0)\n"
            "    pids.append(pid)\n"
            "print('FORKED', len(pids))\n"
        ),
    )
    assert res.ok is False
    assert "FORKED" not in res.stdout


def test_sandbox_escape_4_infinite_loop_killed_by_timeout(docker_sandbox: SandboxRunner) -> None:
    """Escape #4: CPU spin loop must be terminated cleanly and return structured timeout error."""
    res = docker_sandbox.run(
        language="python",
        code="while True:\n    pass\n",
        timeout_sec=1.5,
    )
    assert res.ok is False
    assert res.error is not None
    assert "timed out" in res.error.lower()


def test_sandbox_escape_5_huge_output_capped(docker_sandbox: SandboxRunner) -> None:
    """Escape #5: huge SQL rowsets and massive Python stdout are hard-capped."""
    sql_res = docker_sandbox.run(
        language="sql",
        code="SELECT range AS i, repeat('A', 200) AS pad FROM range(5000)",
    )
    assert sql_res.ok is True
    assert len(sql_res.rows) == 100
    assert sql_res.truncated is True

    py_res = docker_sandbox.run(
        language="python",
        code="print('B' * 100000)",
    )
    assert py_res.ok is True
    assert len(py_res.stdout.encode("utf-8")) <= 8192
    assert py_res.truncated is True


def test_sandbox_escape_6_env_vars_and_external_files_isolated(
    docker_sandbox: SandboxRunner,
) -> None:
    """Escape #6: host secrets are absent from container env and DuckDB blocks external reads."""
    py_res = docker_sandbox.run(
        language="python",
        code="import os\nprint(json.dumps(sorted(os.environ.keys())))",
    )
    assert py_res.ok is True
    env_keys = set(json.loads(py_res.stdout))
    assert not (
        env_keys
        & {
            "GEMINI_API_KEY",
            "DATABASE_URL",
            "AUTH_JWT_SECRET",
            "POSTGRES_PASSWORD",
            "HF_TOKEN",
            "PRIME_API_KEY",
        }
    )

    sql_res = docker_sandbox.run(
        language="sql",
        code="SELECT * FROM read_text('/etc/passwd')",
    )
    assert sql_res.ok is False


def test_sandbox_rejects_code_exceeding_4kb_limit(docker_sandbox: SandboxRunner) -> None:
    """Tool input above 4096 bytes is rejected before launching container."""
    res = docker_sandbox.run(language="python", code="x = 1\n" * 1000)
    assert res.ok is False
    assert res.error is not None
    assert "4096" in res.error


@pytest.fixture
async def mcp_sandbox_env(tmp_path: Path) -> AsyncIterator[dict[str, Any]]:
    """Live MCP server test fixture verifying allowlist, scope, audit, and output caps."""
    priv_path = tmp_path / "signing_key.pem"
    jwks_path = tmp_path / "jwks.json"
    ensure_keypair(priv_path, jwks_path)

    base_cfg = Settings(
        auth_private_key_path=priv_path,
        auth_jwks_path=jwks_path,
        mcp_tool_timeout_sec=10.0,
        mcp_allowed_tools="hybrid_search,query_event_metrics,run_sandbox",
    )
    pools = DatabasePools(base_cfg)
    await pools.open()
    redis_client = aioredis.from_url(base_cfg.redis_url.get_secret_value(), decode_responses=True)
    runner = SandboxRunner(parquet_path=DEFAULT_PARQUET_PATH, provider="docker", timeout_sec=8.0)
    try:
        yield {
            "cfg": base_cfg,
            "pools": pools,
            "redis": redis_client,
            "runner": runner,
        }
    finally:
        await redis_client.aclose()
        await pools.close()


async def test_mcp_run_sandbox_allowlist_scope_and_audit(
    mcp_sandbox_env: dict[str, Any],
) -> None:
    """`run_sandbox` stays disabled by default and requires allowlist + `tools:run_sandbox`."""
    cfg: Settings = mcp_sandbox_env["cfg"]
    pools: DatabasePools = mcp_sandbox_env["pools"]
    redis_client = mcp_sandbox_env["redis"]
    runner: SandboxRunner = mcp_sandbox_env["runner"]

    default_lock = load_tools_lock(Path("config/tools.lock.json"))
    assert build_tool_manifest()["manifest_sha256"] == default_lock["manifest_sha256"]

    # Default config denies `run_sandbox` (not allowlisted).
    default_cfg = Settings(
        auth_private_key_path=cfg.auth_private_key_path,
        auth_jwks_path=cfg.auth_jwks_path,
    )
    app_default = create_mcp_app(
        settings=default_cfg,
        pools=pools,
        redis_client=redis_client,
        sandbox_runner_override=runner,
    )
    user_id = f"sbx-user-{uuid.uuid4().hex[:8]}"
    expected_user_hash = hash_user_id(user_id, salt=cfg.auth_issuer)
    tok_full = mint_token(
        tenant_id="acme_corp",
        role="analyst",
        user_id=user_id,
        audience=cfg.auth_audience_mcp,
        issuer=cfg.auth_issuer,
        private_key_path=cfg.auth_private_key_path,
        jwks_path=cfg.auth_jwks_path,
        ttl_sec=120,
        scopes=["tools:hybrid_search", "tools:run_sandbox"],
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_default), base_url="http://testserver"
    ) as client:
        resp_denied = await client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {tok_full}",
                "Mcp-Protocol-Version": MCP_PROTOCOL_VERSION,
                "Mcp-Method": "tools/call",
                "Mcp-Name": "run_sandbox",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "run_sandbox",
                    "arguments": {"language": "sql", "code": "SELECT 1"},
                },
            },
        )
        assert resp_denied.status_code == 403

    # Opt-in config exposes `run_sandbox` and rejects callers lacking `tools:run_sandbox`.
    app_optin = create_mcp_app(
        settings=cfg,
        pools=pools,
        redis_client=redis_client,
        sandbox_runner_override=runner,
    )
    tok_no_scope = mint_token(
        tenant_id="acme_corp",
        role="analyst",
        user_id=user_id,
        audience=cfg.auth_audience_mcp,
        issuer=cfg.auth_issuer,
        private_key_path=cfg.auth_private_key_path,
        jwks_path=cfg.auth_jwks_path,
        ttl_sec=120,
        scopes=["tools:hybrid_search"],
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_optin), base_url="http://testserver"
    ) as client:
        tools_list = await client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {tok_full}",
                "Mcp-Protocol-Version": MCP_PROTOCOL_VERSION,
                "Mcp-Method": "tools/list",
            },
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert tools_list.status_code == 200
        tool_names = [t["name"] for t in tools_list.json()["result"]["tools"]]
        assert "run_sandbox" in tool_names

        no_scope_resp = await client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {tok_no_scope}",
                "Mcp-Protocol-Version": MCP_PROTOCOL_VERSION,
                "Mcp-Method": "tools/call",
                "Mcp-Name": "run_sandbox",
            },
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "run_sandbox",
                    "arguments": {"language": "sql", "code": "SELECT 1"},
                },
            },
        )
        assert no_scope_resp.status_code == 403

        ok_resp = await client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {tok_full}",
                "Mcp-Protocol-Version": MCP_PROTOCOL_VERSION,
                "Mcp-Method": "tools/call",
                "Mcp-Name": "run_sandbox",
            },
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "run_sandbox",
                    "arguments": {
                        "language": "sql",
                        "code": "SELECT COUNT(*) AS n FROM events",
                    },
                },
            },
        )
        assert ok_resp.status_code == 200
        payload = ok_resp.json()["result"]
        assert payload["ok"] is True
        assert int(payload["rows"][0]["n"]) >= 50_000

    with psycopg.connect(cfg.database_url_auditor.get_secret_value()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT decision, reason, tool
                FROM audit_log
                WHERE user_hash = %s AND tool = 'run_sandbox'
                ORDER BY ts ASC
                """,
                (expected_user_hash,),
            )
            audit_rows = cur.fetchall()
    decisions = {(str(r[0]), str(r[1])) for r in audit_rows}
    assert ("deny", "tool_not_allowlisted") in decisions
    assert ("deny", "insufficient_scope") in decisions
    assert ("allow", "ok") in decisions
