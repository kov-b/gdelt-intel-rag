#!/usr/bin/env python3
"""Collect public-domain and CC-BY-4.0 tenant corpus documents respecting robots.txt (Z5.2)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import re
import time
import uuid
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
import yaml

from gdelt_intel.governance.pii import redact_pii

_USER_AGENT = "gdelt-intel-rag/2.0 (contact: maint@gdelt-intel.dev)"
_COUNTRY_NAME_TO_ISO: dict[str, str] = {
    "china": "CN",
    "germany": "DE",
    "united kingdom": "GB",
    "france": "FR",
    "japan": "JP",
    "india": "IN",
    "brazil": "BR",
    "russia": "RU",
    "ukraine": "UA",
    "iran": "IR",
    "israel": "IL",
    "south korea": "KR",
    "canada": "CA",
    "mexico": "MX",
    "singapore": "SG",
    "egypt": "EG",
    "south africa": "ZA",
    "netherlands": "NL",
    "poland": "PL",
    "turkey": "TR",
    "saudi arabia": "SA",
    "united arab emirates": "AE",
    "taiwan": "TW",
    "vietnam": "VN",
    "indonesia": "ID",
    "nigeria": "NG",
    "kenya": "KE",
    "argentina": "AR",
    "colombia": "CO",
    "spain": "ES",
    "italy": "IT",
}

_EMAIL_SCRUB_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WS_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_WS_SPACE_RE = re.compile(r"[ \t]{2,}")

_BOILERPLATE_TITLE_SUBSTRS: tuple[str, ...] = (
    "agency information collection",
    "use of foreign-built small passenger",
    "commercial gauger",
    "accreditation and approval of",
    "notice of ofac sanctions action",
)

_TENANT_FR_AGENCIES: dict[str, tuple[str, ...]] = {
    "acme_corp": (
        "commerce-department",
        "industry-and-security-bureau",
        "u-s-customs-and-border-protection",
        "transportation-department",
        "energy-department",
    ),
    "beta_bank": (
        "treasury-department",
        "securities-and-exchange-commission",
        "commodity-futures-trading-commission",
        "financial-crimes-enforcement-network",
        "federal-reserve-system",
    ),
}

_TENANT_WB_QUERIES: dict[str, tuple[tuple[str, str], ...]] = {
    "acme_corp": (
        ("supply chain port maritime trade", "Policy Research Working Paper"),
        ("export controls tariffs logistics customs", "Policy Research Working Paper"),
        ("infrastructure corridor transport port", "Economic and Sector Work"),
        ("semiconductor manufacturing industrial policy", "Policy Research Working Paper"),
        ("freight rail container shipping emissions", "Policy Research Working Paper"),
        ("critical minerals value chain trade", "Economic and Sector Work"),
    ),
    "beta_bank": (
        ("anti-money laundering banking sanctions", "Policy Research Working Paper"),
        ("sovereign debt financial stability bank", "Policy Research Working Paper"),
        ("financial sector assessment credit risk", "Economic and Sector Work"),
        ("central bank digital currency payment systems", "Policy Research Working Paper"),
        ("cross-border capital flows FX reserves", "Policy Research Working Paper"),
        ("bank liquidity stress test systemic risk", "Economic and Sector Work"),
    ),
}


class _HtmlToMarkdownParser(HTMLParser):
    """Minimal stdlib HTML -> Markdown converter preserving headings, lists, and tables."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._in_table = False
        self._table_rows: list[list[str]] = []
        self._cur_row: list[str] = []
        self._in_cell = False
        self._cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        low = tag.lower()
        if low in {"script", "style", "noscript"}:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if low in {"h1", "h2", "h3", "h4"}:
            level = int(low[1])
            self._parts.append(f"\n\n{'#' * level} ")
        elif low in {"p", "div", "section"}:
            self._parts.append("\n\n")
        elif low == "br":
            self._parts.append("\n")
        elif low == "li":
            self._parts.append("\n- ")
        elif low == "table":
            self._in_table = True
            self._table_rows = []
        elif low == "tr" and self._in_table:
            self._cur_row = []
        elif low in {"th", "td"} and self._in_table:
            self._in_cell = True
            self._cell_parts = []

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in {"script", "style", "noscript"}:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if low in {"th", "td"} and self._in_table:
            cell = " ".join("".join(self._cell_parts).split()).replace("|", "/")
            self._cur_row.append(cell)
            self._in_cell = False
        elif low == "tr" and self._in_table:
            if any(c for c in self._cur_row):
                self._table_rows.append(self._cur_row)
            self._cur_row = []
        elif low == "table" and self._in_table:
            self._in_table = False
            if self._table_rows:
                cols = max(len(r) for r in self._table_rows)
                lines: list[str] = ["\n"]
                for ridx, row in enumerate(self._table_rows[:40]):
                    padded = row + [""] * (cols - len(row))
                    lines.append("| " + " | ".join(padded) + " |")
                    if ridx == 0:
                        lines.append("| " + " | ".join("---" for _ in range(cols)) + " |")
                lines.append("\n")
                self._parts.extend(lines)
        elif low in {"h1", "h2", "h3", "h4", "p"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_cell:
            self._cell_parts.append(data)
        else:
            self._parts.append(data)

    def to_markdown(self) -> str:
        raw = "".join(self._parts)
        lines = [_WS_SPACE_RE.sub(" ", ln).strip() for ln in raw.splitlines()]
        joined = "\n".join(lines)
        return _WS_MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def html_to_markdown(html_text: str) -> str:
    """Convert HTML fragment to compact Markdown keeping tables and headings."""
    parser = _HtmlToMarkdownParser()
    parser.feed(html_text)
    parser.close()
    return parser.to_markdown()


def sanitize_public_text(text: str, *, max_words: int = 4500) -> str:
    """Scrub emails/PII and cap length cleanly at word boundaries."""
    no_emails = _EMAIL_SCRUB_RE.sub("[REDACTED_EMAIL]", text)
    scrubbed, _cnt = redact_pii(no_emails)
    scrubbed = _WS_MULTI_NEWLINE_RE.sub("\n\n", scrubbed).strip()
    words = scrubbed.split()
    if len(words) > max_words:
        scrubbed = " ".join(words[:max_words])
    return scrubbed


def infer_country_iso2(text: str) -> str | None:
    """Infer primary mentioned country ISO-2 code if clear in title/lead."""
    low = text[:1200].lower()
    for name, iso in _COUNTRY_NAME_TO_ISO.items():
        if re.search(rf"\b{re.escape(name)}\b", low):
            return iso
    return None


class _HostThrottler:
    """Per-host `<= 1 req/s` limiter + `robots.txt` checker."""

    def __init__(self, client: httpx.AsyncClient, *, min_interval_sec: float = 1.05) -> None:
        self._client = client
        self._min_interval = min_interval_sec
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_ts: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | None] = {}

    async def _wait_slot(self, host: str) -> None:
        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            prev = self._last_ts.get(host, 0.0)
            wait = self._min_interval - (now - prev)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_ts[host] = time.monotonic()

    async def allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        if host not in self._robots:
            robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
            await self._wait_slot(host)
            try:
                resp = await self._client.get(robots_url, timeout=15.0)
                if resp.status_code == 200 and "<html" not in resp.text[:300].lower():
                    rp = RobotFileParser()
                    rp.parse(resp.text.splitlines())
                    self._robots[host] = rp
                else:
                    self._robots[host] = None
            except httpx.HTTPError:
                self._robots[host] = None
        rp_cached = self._robots[host]
        return True if rp_cached is None else rp_cached.can_fetch(_USER_AGENT, url)

    async def get(self, url: str) -> httpx.Response | None:
        if not await self.allowed(url):
            return None
        host = urlparse(url).netloc.lower()
        await self._wait_slot(host)
        for attempt in range(3):
            try:
                resp = await self._client.get(url, timeout=25.0)
                if resp.status_code in {429, 502, 503, 504} and attempt < 2:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                return resp
            except httpx.HTTPError:
                if attempt == 2:
                    return None
                await asyncio.sleep(1.5)
        return None


def _write_corpus_doc(
    out_dir: Path,
    *,
    filename: str,
    meta: dict[str, Any],
    body: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fm_lines = ["---"]
    for k, v in meta.items():
        fm_lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
    fm_lines.append("---")
    content = "\n".join(fm_lines) + "\n\n" + body.strip() + "\n"
    path = out_dir / filename
    path.write_text(content, encoding="utf-8")
    return path


async def _collect_federal_register_for_tenant(
    throttler: _HostThrottler,
    *,
    tenant_id: str,
    target_n: int,
    seen_hashes: set[str],
    out_dir: Path,
    src_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    agencies = _TENANT_FR_AGENCIES[tenant_id]
    per_agency_cap = max(12, (target_n // len(agencies)) + 10)
    collected: list[dict[str, Any]] = []
    skipped_short = 0

    for agency in agencies:
        if len(collected) >= target_n:
            break
        agency_count = 0
        page = 1
        while agency_count < per_agency_cap and len(collected) < target_n and page <= 3:
            list_url = (
                "https://www.federalregister.gov/api/v1/documents.json"
                f"?per_page=40&page={page}&conditions%5Bagencies%5D%5B%5D={agency}"
                "&conditions%5Btype%5D%5B%5D=RULE&conditions%5Btype%5D%5B%5D=PRORULE"
                "&fields%5B%5D=document_number&fields%5B%5D=title"
                "&fields%5B%5D=publication_date&fields%5B%5D=type"
                "&fields%5B%5D=abstract&fields%5B%5D=body_html_url&fields%5B%5D=html_url"
            )
            resp = await throttler.get(list_url)
            if resp is None or resp.status_code != 200:
                break
            results = resp.json().get("results") or []
            if not results:
                break
            for item in results:
                if agency_count >= per_agency_cap or len(collected) >= target_n:
                    break
                doc_num = str(item.get("document_number") or "").strip()
                body_url = str(item.get("body_html_url") or "").strip()
                title = sanitize_public_text(str(item.get("title") or "").strip(), max_words=60)
                if not doc_num or not body_url or not title:
                    continue
                if any(sub in title.lower() for sub in _BOILERPLATE_TITLE_SUBSTRS):
                    continue
                fname = f"fr_{agency[:12]}_{doc_num}.md"
                if (out_dir / fname).is_file():
                    continue
                body_resp = await throttler.get(body_url)
                if body_resp is None or body_resp.status_code != 200:
                    continue
                md_body = sanitize_public_text(html_to_markdown(body_resp.text), max_words=4500)
                words = md_body.split()
                if len(words) < 220:
                    skipped_short += 1
                    continue
                content_sha = hashlib.sha256(f"{title}\n\n{md_body}".encode()).hexdigest()
                if content_sha in seen_hashes:
                    continue
                seen_hashes.add(content_sha)

                pub_date = str(item.get("publication_date") or "2026-12-01")
                doc_type = str(item.get("type") or "Notice").lower().replace(" ", "_")
                doc_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"fr:{tenant_id}:{doc_num}")
                bucket = int(hashlib.sha256(str(doc_uuid).encode()).hexdigest()[:8], 16)
                split_group = "dev" if (bucket % 2 == 0) else "test"
                role = "public" if (bucket % 3 == 0) else "analyst"
                family = f"fr_{agency.replace('-', '_')[:18]}_{doc_type[:12]}"
                meta = {
                    "doc_id": str(doc_uuid),
                    "tenant_id": tenant_id,
                    "access_role": role,
                    "title": title,
                    "event_date": pub_date,
                    "country_iso2": infer_country_iso2(f"{title}\n{md_body}"),
                    "source_id": "federal_register_us",
                    "source_name": src_cfg["name"],
                    "publisher": src_cfg["publisher"],
                    "licence": src_cfg["licence"],
                    "attribution": src_cfg["attribution"],
                    "source_uri": str(item.get("html_url") or body_url),
                    "writer_model": "source_original",
                    "template_family": family,
                    "training_eligible": True,
                    "split_group": split_group,
                    "word_count": len(words),
                    "content_sha256": content_sha,
                    "untrusted_text": False,
                    "is_adversarial": False,
                }
                fname = f"fr_{agency[:12]}_{doc_num}.md"
                rel_path = _write_corpus_doc(out_dir, filename=fname, meta=meta, body=md_body)
                collected.append({**meta, "path": rel_path.as_posix()})
                agency_count += 1
            page += 1
    return collected, skipped_short


async def _collect_world_bank_for_tenant(
    throttler: _HostThrottler,
    *,
    tenant_id: str,
    target_n: int,
    seen_hashes: set[str],
    out_dir: Path,
    src_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    queries = _TENANT_WB_QUERIES[tenant_id]
    collected: list[dict[str, Any]] = []
    skipped_short = 0

    for idx_q, (qterm, docty) in enumerate(queries):
        if len(collected) >= target_n:
            break
        api_url = (
            "https://search.worldbank.org/api/v2/wds?format=json&rows=80"
            f"&qterm={qterm.replace(' ', '+')}"
            f"&docty_exact={docty.replace(' ', '+')}"
            "&fl=id,display_title,docdt,count,docty,url,txturl,abstracts"
        )
        resp = await throttler.get(api_url)
        if resp is None or resp.status_code != 200:
            continue
        docs_map = resp.json().get("documents") or {}
        for key, item in docs_map.items():
            if len(collected) >= target_n:
                break
            if key == "facets" or not isinstance(item, dict):
                continue
            wb_id = str(item.get("id") or "").strip()
            txt_url = str(item.get("txturl") or "").strip()
            raw_title = " ".join(str(item.get("display_title") or "").split())
            title = sanitize_public_text(raw_title, max_words=50)
            if not wb_id or not txt_url or not title:
                continue
            fname = f"wb_{wb_id}.md"
            if (out_dir / fname).is_file():
                continue
            txt_url_https = (
                txt_url.replace(
                    "http://documents.worldbank.org/", "https://documents.worldbank.org/", 1
                )
                if txt_url.startswith("http://documents.worldbank.org/")
                else txt_url
            )
            txt_resp = await throttler.get(txt_url_https)
            if txt_resp is None or txt_resp.status_code != 200:
                continue
            md_body = sanitize_public_text(txt_resp.text, max_words=4500)
            words = md_body.split()
            if len(words) < 250:
                skipped_short += 1
                continue
            content_sha = hashlib.sha256(f"{title}\n\n{md_body}".encode()).hexdigest()
            if content_sha in seen_hashes:
                continue
            seen_hashes.add(content_sha)

            raw_dt = str(item.get("docdt") or "2025-01-01")[:10]
            try:
                dt.date.fromisoformat(raw_dt)
            except ValueError:
                raw_dt = "2025-01-01"
            count_field = str(item.get("count") or "")
            country = infer_country_iso2(count_field) or infer_country_iso2(title)
            doc_uuid = uuid.uuid5(uuid.NAMESPACE_URL, f"wb:{tenant_id}:{wb_id}")
            bucket = int(hashlib.sha256(str(doc_uuid).encode()).hexdigest()[:8], 16)
            split_group = "dev" if (bucket % 2 == 0) else "test"
            role = "public" if (bucket % 3 == 0) else "analyst"
            sub_bucket = bucket % 4
            family = f"wb_{docty.lower().replace(' ', '_')[:14]}_b{idx_q}_{sub_bucket}"
            meta = {
                "doc_id": str(doc_uuid),
                "tenant_id": tenant_id,
                "access_role": role,
                "title": title,
                "event_date": raw_dt,
                "country_iso2": country,
                "source_id": "world_bank_wds",
                "source_name": src_cfg["name"],
                "publisher": src_cfg["publisher"],
                "licence": src_cfg["licence"],
                "attribution": src_cfg["attribution"],
                "source_uri": str(item.get("url") or txt_url_https),
                "writer_model": "source_original",
                "template_family": family,
                "training_eligible": True,
                "split_group": split_group,
                "word_count": len(words),
                "content_sha256": content_sha,
                "untrusted_text": False,
                "is_adversarial": False,
            }
            fname = f"wb_{wb_id}.md"
            rel_path = _write_corpus_doc(out_dir, filename=fname, meta=meta, body=md_body)
            collected.append({**meta, "path": rel_path.as_posix()})
    return collected, skipped_short


def _load_existing_public_docs(out_dir: Path) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    if not out_dir.is_dir():
        return docs
    for md_path in sorted(out_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        if not lines or lines[0].strip() != "---":
            continue
        try:
            end_idx = lines[1:].index("---") + 1
        except ValueError:
            continue
        meta: dict[str, Any] = {}
        for ln in lines[1:end_idx]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                meta[k.strip()] = json.loads(v.strip())
        meta["path"] = md_path.as_posix()
        docs.append(meta)
    return docs


async def _collect_all(
    *,
    reg: dict[str, Any],
    out_root: Path,
    target_per_tenant: int,
) -> dict[str, Any]:
    by_id = {s["id"]: s for s in reg["sources"]}
    fr_cfg = by_id["federal_register_us"]
    wb_cfg = by_id["world_bank_wds"]

    seen_hashes: set[str] = set()
    existing_by_tenant: dict[str, list[dict[str, Any]]] = {}
    for tid in ("acme_corp", "beta_bank"):
        existing = _load_existing_public_docs(out_root / tid / "public_docs")
        existing_by_tenant[tid] = existing
        for d in existing:
            sha = str(d.get("content_sha256") or "")
            if sha:
                seen_hashes.add(sha)

    def _needed(tid: str) -> int:
        return max(0, target_per_tenant - len(existing_by_tenant[tid]))

    headers = {"User-Agent": _USER_AGENT}
    summary_by_tenant: dict[str, Any] = {}

    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        throttler = _HostThrottler(client, min_interval_sec=1.05)

        async def _collect_fr() -> dict[str, tuple[list[dict[str, Any]], int]]:
            res: dict[str, tuple[list[dict[str, Any]], int]] = {}
            for tid in ("acme_corp", "beta_bank"):
                need = _needed(tid)
                if need == 0:
                    res[tid] = ([], 0)
                    continue
                res[tid] = await _collect_federal_register_for_tenant(
                    throttler,
                    tenant_id=tid,
                    target_n=max(1, int(need * 0.62)),
                    seen_hashes=seen_hashes,
                    out_dir=out_root / tid / "public_docs",
                    src_cfg=fr_cfg,
                )
            return res

        async def _collect_wb() -> dict[str, tuple[list[dict[str, Any]], int]]:
            res: dict[str, tuple[list[dict[str, Any]], int]] = {}
            for tid in ("acme_corp", "beta_bank"):
                need = _needed(tid)
                if need == 0:
                    res[tid] = ([], 0)
                    continue
                res[tid] = await _collect_world_bank_for_tenant(
                    throttler,
                    tenant_id=tid,
                    target_n=max(1, need - int(need * 0.62)),
                    seen_hashes=seen_hashes,
                    out_dir=out_root / tid / "public_docs",
                    src_cfg=wb_cfg,
                )
            return res

        fr_res, wb_res = await asyncio.gather(_collect_fr(), _collect_wb())

        for tid in ("acme_corp", "beta_bank"):
            fr_docs, fr_short = fr_res[tid]
            wb_docs, wb_short = wb_res[tid]
            docs = existing_by_tenant[tid] + fr_docs + wb_docs
            # Top up via Federal Register if World Bank fell short
            if len(docs) < target_per_tenant:
                extra_fr, extra_short = await _collect_federal_register_for_tenant(
                    throttler,
                    tenant_id=tid,
                    target_n=(target_per_tenant - len(docs)),
                    seen_hashes=seen_hashes,
                    out_dir=out_root / tid / "public_docs",
                    src_cfg=fr_cfg,
                )
                docs.extend(extra_fr)
                fr_short += extra_short

            fams = Counter(d["template_family"] for d in docs)
            licences = Counter(d["licence"] for d in docs)
            words = [int(d["word_count"]) for d in docs]
            summary_by_tenant[tid] = {
                "total_collected": len(docs),
                "by_source": dict(Counter(d["source_id"] for d in docs)),
                "by_licence": dict(licences),
                "by_role": dict(Counter(d["access_role"] for d in docs)),
                "by_split": dict(Counter(d["split_group"] for d in docs)),
                "distinct_families": len(fams),
                "max_family_count": max(fams.values()) if fams else 0,
                "word_count_min": min(words) if words else 0,
                "word_count_median": sorted(words)[len(words) // 2] if words else 0,
                "word_count_max": max(words) if words else 0,
                "skipped_short": fr_short + wb_short,
            }

    return {
        "schema_version": "1.0",
        "kind": "public_corpus_collection",
        "phase": "Z5.2",
        "created_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target_per_tenant": target_per_tenant,
        "tenants": summary_by_tenant,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect real public-domain & CC-BY tenant docs.")
    parser.add_argument("--sources", type=Path, default=Path("data/sources.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/tenant_docs_v2"))
    parser.add_argument("--target-per-tenant", type=int, default=260)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/ingest/z5_public_collection.json")
    )
    args = parser.parse_args(argv)

    reg = yaml.safe_load(args.sources.read_text(encoding="utf-8"))
    rep = asyncio.run(
        _collect_all(
            reg=reg,
            out_root=args.out_dir,
            target_per_tenant=args.target_per_tenant,
        )
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    for tid in ("acme_corp", "beta_bank"):
        if rep["tenants"][tid]["total_collected"] < 250:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
