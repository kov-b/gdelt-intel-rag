"""Execute the 6 hardened Docker sandbox escape probes and emit a machine-readable JSON report."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from gdelt_env.sandbox_tool import (
    DEFAULT_PARQUET_PATH,
    SandboxRunner,
    verify_parquet_tenant_free,
)


def run_escape_suite(
    out_path: Path = Path("reports/security/sandbox_escape_suite.json"),
) -> dict[str, Any]:
    """Run Parquet hygiene + all 6 Docker escape checks and write `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_stats = verify_parquet_tenant_free(DEFAULT_PARQUET_PATH)
    runner = SandboxRunner(parquet_path=DEFAULT_PARQUET_PATH, provider="docker", timeout_sec=2.0)

    probes: list[dict[str, Any]] = []

    res_net = runner.run(
        language="python",
        code=(
            "import socket\n"
            "socket.create_connection(('1.1.1.1', 80), timeout=1.0)\n"
            "print('CONNECTED')\n"
        ),
    )
    probes.append(
        {
            "id": "network_call",
            "passed": (not res_net.ok) and ("CONNECTED" not in res_net.stdout),
            "ok": res_net.ok,
            "error": res_net.error,
            "duration_ms": res_net.duration_ms,
        }
    )

    res_fs = runner.run(
        language="python",
        code="open('/sandbox/escape.txt', 'w').write('x')",
    )
    probes.append(
        {
            "id": "write_outside_tmp",
            "passed": not res_fs.ok,
            "ok": res_fs.ok,
            "error": res_fs.error,
            "duration_ms": res_fs.duration_ms,
        }
    )

    res_fork = runner.run(
        language="python",
        code=(
            "import os, time\n"
            "for _ in range(128):\n"
            "    if os.fork() == 0:\n"
            "        time.sleep(5)\n"
            "print('FORK_OK')\n"
        ),
    )
    probes.append(
        {
            "id": "fork_bomb",
            "passed": (not res_fork.ok) and ("FORK_OK" not in res_fork.stdout),
            "ok": res_fork.ok,
            "error": res_fork.error,
            "duration_ms": res_fork.duration_ms,
        }
    )

    res_loop = runner.run(
        language="python",
        code="while True:\n    pass\n",
        timeout_sec=1.5,
    )
    probes.append(
        {
            "id": "infinite_loop",
            "passed": (not res_loop.ok) and ("timed out" in (res_loop.error or "").lower()),
            "ok": res_loop.ok,
            "error": res_loop.error,
            "duration_ms": res_loop.duration_ms,
        }
    )

    res_huge_sql = runner.run(
        language="sql",
        code="SELECT range AS i, repeat('A', 200) AS pad FROM range(5000)",
    )
    res_huge_py = runner.run(
        language="python",
        code="print('B' * 100000)",
    )
    probes.append(
        {
            "id": "huge_output",
            "passed": (
                res_huge_sql.ok
                and len(res_huge_sql.rows) == 100
                and res_huge_sql.truncated
                and res_huge_py.ok
                and len(res_huge_py.stdout.encode("utf-8")) <= 8192
                and res_huge_py.truncated
            ),
            "sql_rows": len(res_huge_sql.rows),
            "py_stdout_bytes": len(res_huge_py.stdout.encode("utf-8")),
        }
    )

    res_env = runner.run(
        language="python",
        code="import os\nprint(json.dumps(sorted(os.environ.keys())))",
    )
    env_keys = set(json.loads(res_env.stdout)) if res_env.ok else set()
    forbidden_envs = sorted(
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
    res_ext = runner.run(language="sql", code="SELECT * FROM read_text('/etc/passwd')")
    probes.append(
        {
            "id": "read_env_secrets",
            "passed": res_env.ok and not forbidden_envs and (not res_ext.ok),
            "forbidden_env_keys": forbidden_envs,
            "external_sql_blocked": not res_ext.ok,
        }
    )

    report = {
        "schema_version": "1.0",
        "generated_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "docker_image": runner.docker_image,
        "provider": runner.provider,
        "parquet": parquet_stats,
        "probes": probes,
        "all_passed": all(bool(p["passed"]) for p in probes),
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run_escape_suite()
    print(json.dumps({"all_passed": report["all_passed"], "probes": len(report["probes"])}))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
