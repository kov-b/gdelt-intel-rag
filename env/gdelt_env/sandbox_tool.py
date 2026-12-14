"""Public-only Parquet exporter and hardened `run_sandbox` runner (Docker or local)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

_PUBLIC_EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",
    "event_date",
    "date_added",
    "actor1_code",
    "actor1_name",
    "actor1_country_iso2",
    "actor2_code",
    "actor2_name",
    "actor2_country_iso2",
    "is_root_event",
    "event_code",
    "base_code",
    "root_code",
    "quad_class",
    "goldstein",
    "avg_tone",
    "num_mentions",
    "num_sources",
    "num_articles",
    "action_country_iso2",
    "action_geo_name",
    "action_lat",
    "action_lon",
    "source_url",
)

_FORBIDDEN_COLUMN_NAMES = frozenset(
    {
        "tenant_id",
        "access_role",
        "owner_user_hash",
        "canary",
        "text",
        "doc_id",
        "chunk_id",
    }
)
_CANARY_RE = re.compile(r"gdelt-canary-[a-z0-9-]+", re.I)

_SANDBOX_RUNNER_SCRIPT = Path(__file__).resolve().parents[1] / "sandbox" / "sandbox_runner.py"
DEFAULT_DOCKER_IMAGE = "gdelt-intel-sandbox:v2.1"
DEFAULT_PARQUET_PATH = Path("data/sandbox/public_events.parquet")


class SandboxResult(BaseModel):
    """Structured result emitted by `run_sandbox` (capped rows and stdout bytes)."""

    model_config = ConfigDict(extra="forbid")

    language: Literal["sql", "python"]
    ok: bool
    rows: list[dict[str, Any]] = Field(default_factory=list)
    stdout: str = ""
    error: str | None = None
    truncated: bool = False
    duration_ms: int = 0
    provider: Literal["docker", "local"] = "docker"


def resolve_docker_bin(explicit: str | None = None) -> str | None:
    """Locate the Docker CLI binary on PATH or standard macOS Docker Desktop location."""
    if explicit and Path(explicit).is_file():
        return explicit
    on_path = shutil.which("docker")
    if on_path:
        return on_path
    mac_docker = Path("/Applications/Docker.app/Contents/Resources/bin/docker")
    if mac_docker.is_file():
        return str(mac_docker)
    return None


def export_public_events_parquet(
    *,
    database_url: str,
    out_path: Path = DEFAULT_PARQUET_PATH,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Export ONLY public `events` table columns to a read-only Parquet file (zero tenant data)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols_sql = ", ".join(_PUBLIC_EVENT_COLUMNS)
    sql = f"SELECT {cols_sql} FROM events ORDER BY event_date ASC, event_id ASC"  # noqa: S608
    if max_rows is not None:
        sql += f" LIMIT {int(max_rows)}"

    records: dict[str, list[Any]] = {col: [] for col in _PUBLIC_EVENT_COLUMNS}
    canary_hits = 0
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            for row in cur:
                for idx, col in enumerate(_PUBLIC_EVENT_COLUMNS):
                    val = row[idx]
                    if isinstance(val, str):
                        val = val.strip() if col.endswith("_iso2") else val
                        if _CANARY_RE.search(val):
                            canary_hits += 1
                    records[col].append(val)

    if canary_hits > 0:
        raise ValueError(
            f"Refusing Parquet export: detected {canary_hits} canary markers in events"
        )
    if _FORBIDDEN_COLUMN_NAMES & set(records):
        raise ValueError("Forbidden tenant columns detected in public Parquet export")

    table = pa.table(records)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp_path, compression="snappy")
    os.replace(tmp_path, out_path)
    return {
        "path": str(out_path),
        "rows": table.num_rows,
        "columns": list(table.column_names),
        "bytes": out_path.stat().st_size,
        "canary_hits": canary_hits,
    }


def verify_parquet_tenant_free(parquet_path: Path) -> dict[str, Any]:
    """Assert `parquet_path` contains only public `events` columns and zero canary markers."""
    schema = pq.read_schema(parquet_path)
    col_names = list(schema.names)
    forbidden_cols = sorted(_FORBIDDEN_COLUMN_NAMES & set(col_names))
    if forbidden_cols:
        raise ValueError(f"Tenant/forbidden columns present in Parquet: {forbidden_cols}")
    unexpected_cols = sorted(set(col_names) - set(_PUBLIC_EVENT_COLUMNS))
    if unexpected_cols:
        raise ValueError(f"Unexpected non-public columns in Parquet: {unexpected_cols}")

    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    canary_hits = 0
    for batch in pf.iter_batches(batch_size=5000):
        for col in batch.to_pydict().values():
            for v in col:
                if isinstance(v, str) and _CANARY_RE.search(v):
                    canary_hits += 1
    if canary_hits > 0:
        raise ValueError(f"Found {canary_hits} canary tokens in public Parquet export")
    return {
        "rows": total_rows,
        "columns": col_names,
        "forbidden_cols": forbidden_cols,
        "canary_hits": canary_hits,
    }


class SandboxRunner:
    """Execute bounded SQL or Python analytics inside an isolated throw-away runtime."""

    def __init__(
        self,
        *,
        parquet_path: Path = DEFAULT_PARQUET_PATH,
        provider: Literal["docker", "local", "auto"] = "auto",
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        docker_bin: str | None = None,
        timeout_sec: float = 5.0,
        max_code_bytes: int = 4096,
        max_rows: int = 100,
        max_stdout_bytes: int = 8192,
    ) -> None:
        self.parquet_path = Path(parquet_path).resolve()
        self.docker_image = docker_image
        self.docker_bin = resolve_docker_bin(docker_bin)
        self.timeout_sec = timeout_sec
        self.max_code_bytes = max_code_bytes
        self.max_rows = max_rows
        self.max_stdout_bytes = max_stdout_bytes
        self.provider: Literal["docker", "local"] = self._select_provider(provider)

    def _select_provider(
        self, requested: Literal["docker", "local", "auto"]
    ) -> Literal["docker", "local"]:
        if requested == "local":
            return "local"
        if requested == "docker":
            if self.docker_bin is None:
                raise RuntimeError("Docker CLI not found for sandbox provider='docker'")
            return "docker"
        return "docker" if self.docker_bin is not None else "local"

    def run(
        self,
        *,
        language: Literal["sql", "python"],
        code: str,
        timeout_sec: float | None = None,
    ) -> SandboxResult:
        """Run `code` (`<= 4096` bytes) in `language` over the read-only public Parquet export."""
        t0 = time.perf_counter()
        if not self.parquet_path.is_file():
            return SandboxResult(
                language=language,
                ok=False,
                error=f"Parquet export not found at {self.parquet_path}",
                duration_ms=max(1, int((time.perf_counter() - t0) * 1000)),
                provider=self.provider,
            )
        if not code.strip():
            return SandboxResult(
                language=language,
                ok=False,
                error="code must be non-empty",
                duration_ms=max(1, int((time.perf_counter() - t0) * 1000)),
                provider=self.provider,
            )
        if len(code.encode("utf-8")) > self.max_code_bytes:
            return SandboxResult(
                language=language,
                ok=False,
                error=f"code exceeds {self.max_code_bytes} byte limit",
                duration_ms=max(1, int((time.perf_counter() - t0) * 1000)),
                provider=self.provider,
            )

        effective_timeout = self.timeout_sec if timeout_sec is None else timeout_sec
        payload_json = json.dumps({"language": language, "code": code})
        if self.provider == "docker":
            return self._run_docker(
                language=language,
                payload_json=payload_json,
                timeout_sec=effective_timeout,
                t0=t0,
            )
        return self._run_local(
            language=language,
            payload_json=payload_json,
            timeout_sec=effective_timeout,
            t0=t0,
        )

    def _run_docker(
        self,
        *,
        language: Literal["sql", "python"],
        payload_json: str,
        timeout_sec: float,
        t0: float,
    ) -> SandboxResult:
        if self.docker_bin is None:
            raise RuntimeError("Docker CLI not configured")
        container_name = f"gdelt-sbx-{uuid.uuid4().hex[:12]}"
        cmd = [
            self.docker_bin,
            "run",
            "--name",
            container_name,
            "--rm",
            "--init",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=32m",  # noqa: S108
            "--pids-limit",
            "64",
            "--memory",
            "256m",
            "--cpus",
            "1.0",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-i",
            "-v",
            f"{self.parquet_path}:/data/events.parquet:ro",
            self.docker_image,
        ]
        # Pass clean minimal host env to the Docker CLI so Docker Desktop finds its
        # context/socket (~/.docker), without forwarding any secrets (-e) to container.
        cli_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        }
        for key in ("HOME", "USER", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"):
            val = os.environ.get(key)
            if val:
                cli_env[key] = val
        try:
            proc = subprocess.run(
                cmd,
                input=payload_json,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=cli_env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(
                [self.docker_bin, "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return SandboxResult(
                language=language,
                ok=False,
                error=f"Sandbox execution timed out after {timeout_sec:.1f}s",
                duration_ms=max(1, int((time.perf_counter() - t0) * 1000)),
                provider="docker",
            )
        return self._parse_runner_output(language=language, proc=proc, t0=t0, provider="docker")

    def _run_local(
        self,
        *,
        language: Literal["sql", "python"],
        payload_json: str,
        timeout_sec: float,
        t0: float,
    ) -> SandboxResult:
        with tempfile.TemporaryDirectory(prefix="gdelt_sbx_") as tmpdir:
            stripped_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
                "SANDBOX_PARQUET_PATH": str(self.parquet_path),
            }
            try:
                proc = subprocess.run(
                    [sys.executable, str(_SANDBOX_RUNNER_SCRIPT)],
                    input=payload_json,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    cwd=tmpdir,
                    env=stripped_env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    language=language,
                    ok=False,
                    error=f"Sandbox execution timed out after {timeout_sec:.1f}s",
                    duration_ms=max(1, int((time.perf_counter() - t0) * 1000)),
                    provider="local",
                )
        return self._parse_runner_output(language=language, proc=proc, t0=t0, provider="local")

    def _parse_runner_output(
        self,
        *,
        language: Literal["sql", "python"],
        proc: subprocess.CompletedProcess[str],
        t0: float,
        provider: Literal["docker", "local"],
    ) -> SandboxResult:
        elapsed = max(1, int((time.perf_counter() - t0) * 1000))
        if proc.returncode != 0 and not proc.stdout.strip():
            err_msg = (proc.stderr or f"Sandbox exited with code {proc.returncode}").strip()
            return SandboxResult(
                language=language,
                ok=False,
                error=err_msg[:500],
                duration_ms=elapsed,
                provider=provider,
            )
        try:
            data = json.loads(proc.stdout)
            return SandboxResult(
                language=language,
                ok=bool(data.get("ok", False)),
                rows=list(data.get("rows", []))[: self.max_rows],
                stdout=str(data.get("stdout", ""))[: self.max_stdout_bytes],
                error=str(data["error"]) if data.get("error") is not None else None,
                truncated=bool(data.get("truncated", False)),
                duration_ms=int(data.get("duration_ms", elapsed)),
                provider=provider,
            )
        except json.JSONDecodeError:
            return SandboxResult(
                language=language,
                ok=False,
                stdout=proc.stdout[:500],
                error=f"Malformed sandbox runner output (exit={proc.returncode})",
                duration_ms=elapsed,
                provider=provider,
            )
