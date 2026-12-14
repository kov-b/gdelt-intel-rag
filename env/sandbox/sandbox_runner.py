"""Hardened container entrypoint executing read-only SQL or Python over public GDELT events."""

from __future__ import annotations

import collections
import contextlib
import datetime as dt
import io
import json
import math
import os
import re
import statistics
import sys
import time
from typing import Any

import duckdb

_MAX_CODE_BYTES = 4096
_MAX_ROWS = 100
_MAX_STDOUT_BYTES = 8192
_DEFAULT_PARQUET = "/data/events.parquet"
_READ_ONLY_SQL_START = re.compile(r"^\s*(?:SELECT|WITH|EXPLAIN|DESCRIBE|SHOW|SUMMARIZE)\b", re.I)
_FORBIDDEN_SQL_KW = re.compile(
    r"\b(?:COPY|EXPORT|IMPORT|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|SET|CALL|"
    r"CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|TRUNCATE|MERGE)\b",
    re.I,
)


def _open_readonly_events_db(parquet_path: str) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '128MB'")
    escaped = parquet_path.replace("'", "''")
    con.execute(f"CREATE TEMP TABLE events AS SELECT * FROM read_parquet('{escaped}')")  # noqa: S608
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def _truncate_utf8(text: str, max_bytes: int) -> tuple[str, bool]:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text, False
    clipped = raw[:max_bytes].decode("utf-8", errors="ignore")
    return clipped, True


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _run_sql(code: str, parquet_path: str) -> dict[str, Any]:
    if not _READ_ONLY_SQL_START.match(code) or _FORBIDDEN_SQL_KW.search(code):
        return {
            "ok": False,
            "rows": [],
            "stdout": "",
            "error": "Only read-only SELECT/WITH/DESCRIBE queries over `events` are allowed.",
            "truncated": False,
        }
    con = _open_readonly_events_db(parquet_path)
    try:
        cur = con.execute(code)
        desc = cur.description or []
        col_names = [str(col[0]) for col in desc]
        fetched = cur.fetchmany(_MAX_ROWS + 1)
        row_truncated = len(fetched) > _MAX_ROWS
        rows_raw = fetched[:_MAX_ROWS]
        rows = [
            {col_names[idx]: _json_safe(val) for idx, val in enumerate(row)} for row in rows_raw
        ]
        rendered, out_truncated = _truncate_utf8(json.dumps(rows), _MAX_STDOUT_BYTES)
        return {
            "ok": True,
            "rows": rows,
            "stdout": rendered,
            "error": None,
            "truncated": bool(row_truncated or out_truncated),
        }
    except Exception as exc:
        return {
            "ok": False,
            "rows": [],
            "stdout": "",
            "error": f"{type(exc).__name__}: {exc}",
            "truncated": False,
        }
    finally:
        con.close()


def _run_python(code: str, parquet_path: str) -> dict[str, Any]:
    con = _open_readonly_events_db(parquet_path)
    rows_capture: list[dict[str, Any]] = []
    rows_truncated = False

    def _sql(query: str) -> list[dict[str, Any]]:
        nonlocal rows_truncated
        res = _run_sql(query, parquet_path)
        if not res["ok"]:
            raise ValueError(str(res["error"]))
        out_rows: list[dict[str, Any]] = list(res["rows"])
        if res["truncated"]:
            rows_truncated = True
        rows_capture[:] = out_rows[:_MAX_ROWS]
        return out_rows

    stdout_buf = io.StringIO()
    namespace: dict[str, Any] = {
        "__name__": "__sandbox__",
        "sql": _sql,
        "duckdb_conn": con,
        "json": json,
        "math": math,
        "statistics": statistics,
        "collections": collections,
        "datetime": dt,
        "result": None,
    }
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stdout_buf):
            exec(compile(code, "<sandbox>", "exec"), namespace, namespace)  # noqa: S102
        captured = stdout_buf.getvalue()
        if not captured and namespace.get("result") is not None:
            captured = json.dumps(_json_safe(namespace["result"]))
        stdout_text, stdout_truncated = _truncate_utf8(captured, _MAX_STDOUT_BYTES)
        return {
            "ok": True,
            "rows": rows_capture[:_MAX_ROWS],
            "stdout": stdout_text,
            "error": None,
            "truncated": bool(rows_truncated or stdout_truncated),
        }
    except Exception as exc:
        captured = stdout_buf.getvalue()
        stdout_text, stdout_truncated = _truncate_utf8(captured, _MAX_STDOUT_BYTES)
        return {
            "ok": False,
            "rows": rows_capture[:_MAX_ROWS],
            "stdout": stdout_text,
            "error": f"{type(exc).__name__}: {exc}",
            "truncated": bool(rows_truncated or stdout_truncated),
        }
    finally:
        con.close()


def main() -> int:
    t0 = time.perf_counter()
    parquet_path = os.environ.get("SANDBOX_PARQUET_PATH", _DEFAULT_PARQUET)
    try:
        raw_stdin = sys.stdin.read()
        payload = json.loads(raw_stdin) if raw_stdin.strip() else {}
        language = str(payload.get("language", ""))
        code = str(payload.get("code", ""))
        if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
            out: dict[str, Any] = {
                "language": language,
                "ok": False,
                "rows": [],
                "stdout": "",
                "error": f"Code exceeds max limit of {_MAX_CODE_BYTES} bytes",
                "truncated": False,
            }
        elif language == "sql":
            out = {"language": "sql", **_run_sql(code, parquet_path)}
        elif language == "python":
            out = {"language": "python", **_run_python(code, parquet_path)}
        else:
            out = {
                "language": language,
                "ok": False,
                "rows": [],
                "stdout": "",
                "error": f"Unsupported language: {language!r}",
                "truncated": False,
            }
    except Exception as exc:
        out = {
            "language": "",
            "ok": False,
            "rows": [],
            "stdout": "",
            "error": f"{type(exc).__name__}: {exc}",
            "truncated": False,
        }
    out["duration_ms"] = max(1, int((time.perf_counter() - t0) * 1000))
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
