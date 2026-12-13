"""Unit tests for PII scanning, key rotation, admin claims, kill switch, and audit hashing."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import redis.asyncio as aioredis

from gdelt_intel.auth.tokens import AuthError, TokenVerifier, ensure_keypair, mint_token
from gdelt_intel.config import Settings
from gdelt_intel.governance.audit_chain import compute_audit_row_hash
from gdelt_intel.governance.key_rotation import retire_signing_keys, rotate_signing_key
from gdelt_intel.governance.pii import redact_pii, scan_pii


@pytest.mark.unit
def test_pii_scan_and_redaction_without_date_false_positives() -> None:
    sample = (
        "Briefing dated 2026-12-08 for Hamburg hub. "
        "Contact analyst@example.com or +49 30 9018 2010 "
        "regarding settlement IBAN DE89370400440532013000."
    )
    findings = scan_pii(sample)
    kinds = [f.kind for f in findings]
    assert kinds == ["email", "phone", "iban"]

    redacted, remapped = redact_pii(sample)
    assert len(remapped) == 3
    assert "2026-12-08" in redacted
    assert "analyst@example.com" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_IBAN]" in redacted


@pytest.mark.unit
def test_key_rotation_overlap_and_retirement(tmp_path: Path) -> None:
    priv = tmp_path / "signing_key.pem"
    jwks = tmp_path / "jwks.json"
    cfg = Settings(_env_file=None, auth_private_key_path=priv, auth_jwks_path=jwks)

    kid_v1 = ensure_keypair(priv, jwks)
    tok_v1 = mint_token(
        tenant_id="acme_corp",
        role="restricted",
        user_id="admin-1",
        audience=cfg.auth_audience_api,
        issuer=cfg.auth_issuer,
        private_key_path=priv,
        jwks_path=jwks,
        admin=True,
    )

    kid_v2 = rotate_signing_key(priv, jwks)
    assert kid_v2 != kid_v1
    tok_v2 = mint_token(
        tenant_id="acme_corp",
        role="restricted",
        user_id="admin-1",
        audience=cfg.auth_audience_api,
        issuer=cfg.auth_issuer,
        private_key_path=priv,
        jwks_path=jwks,
        admin=True,
    )

    jwks_data = json.loads(jwks.read_text(encoding="utf-8"))
    assert [k["kid"] for k in jwks_data["keys"]] == [kid_v2, kid_v1]

    # Overlap grace period: BOTH old and new tokens verify and keep admin claim.
    verifier = TokenVerifier(
        jwks_path=jwks,
        expected_issuer=cfg.auth_issuer,
        expected_audience=cfg.auth_audience_api,
    )
    c1 = verifier.verify_with_claims(tok_v1)
    c2 = verifier.verify_with_claims(tok_v2)
    assert c1.is_admin is True and c2.is_admin is True

    # Retire old key: new token still passes, old token now rejected.
    removed = retire_signing_keys(jwks, keep_kid=kid_v2)
    assert removed == [kid_v1]
    verifier.reload_jwks()
    assert verifier.verify(tok_v2).tenant_id == "acme_corp"
    with pytest.raises(AuthError, match="Unknown JWT kid"):
        verifier.verify_with_claims(tok_v1)

    with pytest.raises(ValueError, match="refusing to empty"):
        retire_signing_keys(jwks, keep_kid="nonexistent")


@pytest.mark.unit
def test_compute_audit_row_hash_detects_single_field_mutation() -> None:
    ts = dt.datetime(2026, 12, 13, 1, 2, 3, 456789, tzinfo=dt.UTC)
    prev = "a" * 64
    h1 = compute_audit_row_hash(
        row_id=42,
        ts=ts,
        trace_id="tr-1",
        tenant_id="acme_corp",
        role="analyst",
        user_hash="b" * 64,
        actor="mcp_server",
        action="tools_call",
        method="tools/call",
        tool="hybrid_search",
        args_sha256="c" * 64,
        decision="allow",
        reason="ok",
        latency_ms=12.34,
        result_bytes=512,
        offloaded=False,
        prev_hash=prev,
    )
    h2 = compute_audit_row_hash(
        row_id=42,
        ts=ts,
        trace_id="tr-1",
        tenant_id="acme_corp",
        role="analyst",
        user_hash="b" * 64,
        actor="mcp_server",
        action="tools_call",
        method="tools/call",
        tool="hybrid_search",
        args_sha256="c" * 64,
        decision="deny",
        reason="ok",
        latency_ms=12.34,
        result_bytes=512,
        offloaded=False,
        prev_hash=prev,
    )
    assert len(h1) == 64
    assert h1 != h2


@pytest.mark.unit
async def test_incident_kill_switch_blocks_api_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gdelt_intel.api.main import create_app

    class _NoopRedis:
        async def ping(self) -> bool:
            return True

        async def aclose(self) -> None:
            return None

    class _DummyEmbedder:
        model_name = "dummy"
        dim = 384

        def get_tokenizer(self) -> Any:
            raise NotImplementedError

        async def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(aioredis, "from_url", lambda *_args, **_kwargs: _NoopRedis(), raising=True)
    priv = tmp_path / "k.pem"
    jwks = tmp_path / "j.json"
    cfg = Settings(
        _env_file=None,
        app_env="ci",
        auth_private_key_path=priv,
        auth_jwks_path=jwks,
        kill_switch_disable_cache_and_tools=True,
    )
    ensure_keypair(priv, jwks)
    tok = mint_token(
        tenant_id="acme_corp",
        role="analyst",
        user_id="u-ks",
        audience=cfg.auth_audience_api,
        issuer=cfg.auth_issuer,
        private_key_path=priv,
        jwks_path=jwks,
    )
    app = create_app(cfg, embedder=_DummyEmbedder())
    async with app.router.lifespan_context(app):
        assert app.state.semantic_cache is None
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://api.test"
        ) as client:
            res = await client.post(
                "/query",
                headers={"Authorization": f"Bearer {tok}"},
                json={"question": "Germany ports"},
            )
            assert res.status_code == 503
            assert "containment" in res.json()["detail"].lower()
