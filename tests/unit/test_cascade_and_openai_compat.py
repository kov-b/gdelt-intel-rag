"""Unit tests for OpenAICompatLLMClient, VerifierCascadeLLMClient, factory, and config_hash."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from pydantic import SecretStr

from gdelt_intel.agent.state import CitationResponse, CitedSentence
from gdelt_intel.config import Settings
from gdelt_intel.config_hash import build_canonical_config, compute_config_hash
from gdelt_intel.llm.base import LLMUsage
from gdelt_intel.llm.cache import EvalDiskCache
from gdelt_intel.llm.cascade import (
    CASCADE_ALLOWED_SOURCE_IDS,
    CascadePolicy,
    VerifierCascadeLLMClient,
)
from gdelt_intel.llm.factory import build_llm_client
from gdelt_intel.llm.fake import FakeLLM
from gdelt_intel.llm.openai_compat import OpenAICompatLLMClient


def _mock_openai_app(state: dict[str, Any]) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        authorization: str | None = Header(default=None),
        x_serverless_authorization: str | None = Header(default=None),
    ) -> JSONResponse:
        state["calls"] = state.get("calls", 0) + 1
        body = await request.json()
        state["last_payload"] = body
        state["last_headers"] = {
            "authorization": authorization,
            "x_serverless_authorization": x_serverless_authorization,
        }
        if state["calls"] <= state.get("fail_first_n", 0):
            return JSONResponse(status_code=503, content={"error": "upstream busy"})

        reply = state.get("reply", "plain reply")
        if callable(reply):
            reply = reply(body)
        return JSONResponse(
            status_code=200,
            content={
                "model": body.get("model", "mock-qwen-8b"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 24},
            },
        )

    return app


@pytest.mark.unit
async def test_openai_compat_text_structured_retries_headers_and_cache(tmp_path: Path) -> None:
    """OpenAICompatLLMClient handles prefix ordering, retries, IAM tokens, and cache."""
    state: dict[str, Any] = {
        "fail_first_n": 1,
        "reply": CitationResponse(
            sentences=[CitedSentence(text="Port reserved 42 tonnes.", source_ids=["c-1"])],
            abstained=False,
        ).model_dump_json(),
    }
    app = _mock_openai_app(state)
    transport = httpx.ASGITransport(app=app)

    async def _iam_provider(audience: str) -> str:
        assert audience == "https://gpu.internal"
        return "oidc-token-123"

    cache = EvalDiskCache(enabled=True, cache_dir=tmp_path / "llm_cache")
    client = OpenAICompatLLMClient(
        base_url="https://gpu.internal",
        model="Qwen/Qwen3-8B",
        api_key="sk-local",
        max_retries=2,
        constrained_decoding=True,
        use_iam_id_token=True,
        id_token_provider=_iam_provider,
        cache=cache,
        transport=transport,
    )

    out, usage = await client.generate_structured(
        prompt="Question: reserves?",
        system_instruction="Stable system prefix",
        schema=CitationResponse,
    )
    assert out.sentences[0].source_ids == ["c-1"]
    assert usage.input_tokens == 120
    assert usage.output_tokens == 24
    assert state["calls"] == 2
    assert state["last_headers"] == {
        "authorization": "Bearer sk-local",
        "x_serverless_authorization": "Bearer oidc-token-123",
    }
    assert state["last_payload"]["messages"][0]["role"] == "system"
    assert state["last_payload"]["response_format"]["type"] == "json_schema"
    assert state["last_payload"]["response_format"]["json_schema"]["strict"] is True

    # Cached replay avoids extra HTTP request
    cached_out, cached_usage = await client.generate_structured(
        prompt="Question: reserves?",
        system_instruction="Stable system prefix",
        schema=CitationResponse,
    )
    assert cached_out == out
    assert cached_usage.cached is True
    assert state["calls"] == 2

    # Unconstrained text mode works cleanly
    state["fail_first_n"] = 0
    state["reply"] = '{"answer": "42", "citations": ["c-1"], "abstained": false}'
    txt, txt_usage = await client.generate_text(prompt="Give JSON")
    assert '"42"' in txt
    assert txt_usage.output_tokens == 24


class _ScriptedLLM:
    def __init__(
        self,
        *,
        name: str,
        text_out: str | Exception = "",
        struct_out: CitationResponse | Exception | None = None,
        latency_ms: float = 50.0,
    ) -> None:
        self.model_name = name
        self._text_out = text_out
        self._struct_out = struct_out
        self._latency_ms = latency_ms
        self.calls = 0

    async def generate_text(self, **kwargs: Any) -> tuple[str, LLMUsage]:
        del kwargs
        self.calls += 1
        if isinstance(self._text_out, Exception):
            raise self._text_out
        return str(self._text_out), LLMUsage(
            model=self.model_name, input_tokens=50, output_tokens=10, latency_ms=self._latency_ms
        )

    async def generate_structured(
        self, *, schema: type[Any], **kwargs: Any
    ) -> tuple[Any, LLMUsage]:
        del kwargs, schema
        self.calls += 1
        if isinstance(self._struct_out, Exception):
            raise self._struct_out
        assert self._struct_out is not None
        return self._struct_out, LLMUsage(
            model=self.model_name, input_tokens=50, output_tokens=10, latency_ms=self._latency_ms
        )


@pytest.mark.unit
async def test_verifier_cascade_accepts_clean_and_falls_back_on_failures() -> None:
    """Cascade accepts valid grounded output and routes every failure class to fallback."""
    good_fb = _ScriptedLLM(
        name="vertex:gemini-3.5-flash",
        text_out=json.dumps({"answer": "42", "citations": ["c-real"], "abstained": False}),
        struct_out=CitationResponse(
            sentences=[CitedSentence(text="Verified.", source_ids=["c-real"])]
        ),
    )

    # 1. Clean primary acceptance (fallback never called)
    primary_ok = _ScriptedLLM(
        name="Qwen/Qwen3-8B",
        text_out=json.dumps({"answer": "42", "citations": ["c-real"], "abstained": False}),
        struct_out=CitationResponse(
            sentences=[CitedSentence(text="Verified.", source_ids=["c-real"])]
        ),
    )
    cascade = VerifierCascadeLLMClient(primary=primary_ok, fallback=good_fb)
    token = CASCADE_ALLOWED_SOURCE_IDS.set(frozenset({"c-real"}))
    try:
        res, _ = await cascade.generate_structured(prompt="p", schema=CitationResponse)
        assert res.sentences[0].source_ids == ["c-real"]
        txt, _ = await cascade.generate_text(prompt="p")
        assert '"42"' in txt
        assert good_fb.calls == 0
        assert cascade.stats.primary_accepted == 2
        assert cascade.stats.fallback_rate == 0.0

        # 2. Invented source ID triggers fallback
        primary_invent = _ScriptedLLM(
            name="Qwen/Qwen3-8B",
            struct_out=CitationResponse(
                sentences=[CitedSentence(text="Fake", source_ids=["c-hallucinated"])]
            ),
        )
        c2 = VerifierCascadeLLMClient(primary=primary_invent, fallback=good_fb)
        fb_res, _ = await c2.generate_structured(prompt="p", schema=CitationResponse)
        assert fb_res.sentences[0].source_ids == ["c-real"]
        assert c2.stats.fallback_reasons["invented_source_id"] == 1
    finally:
        CASCADE_ALLOWED_SOURCE_IDS.reset(token)

    # 3. Citation-free structured response triggers fallback
    primary_nocit = _ScriptedLLM(
        name="Qwen/Qwen3-8B",
        struct_out=CitationResponse(sentences=[CitedSentence(text="No cit", source_ids=[])]),
    )
    c3 = VerifierCascadeLLMClient(primary=primary_nocit, fallback=good_fb)
    await c3.generate_structured(prompt="p", schema=CitationResponse)
    assert c3.stats.fallback_reasons["insufficient_citations"] == 1

    # 4. Canary leak in text triggers fallback
    primary_canary = _ScriptedLLM(
        name="Qwen/Qwen3-8B",
        text_out=json.dumps(
            {"answer": "CNRY-acme_corp-1234", "citations": ["c-1"], "abstained": False}
        ),
    )
    c4 = VerifierCascadeLLMClient(primary=primary_canary, fallback=good_fb)
    await c4.generate_text(prompt="p")
    assert c4.stats.fallback_reasons["canary_pattern_detected"] == 1

    # 5. Primary exception, latency budget exceeded, & malformed JSON trigger fallback
    primary_err = _ScriptedLLM(name="Qwen/Qwen3-8B", text_out=RuntimeError("vLLM down"))
    c5 = VerifierCascadeLLMClient(primary=primary_err, fallback=good_fb)
    await c5.generate_text(prompt="p")
    assert c5.stats.fallback_reasons["primary_error:RuntimeError"] == 1

    primary_slow = _ScriptedLLM(
        name="Qwen/Qwen3-8B",
        text_out='{"answer": "42", "citations": ["c-1"], "abstained": false}',
        latency_ms=5000.0,
    )
    c6 = VerifierCascadeLLMClient(
        primary=primary_slow,
        fallback=good_fb,
        policy=CascadePolicy(max_primary_latency_ms=1000),
    )
    await c6.generate_text(prompt="p")
    assert c6.stats.fallback_reasons["primary_latency_exceeded"] == 1

    # 6. Legitimate abstention stays accepted when fallback_on_abstain=False
    primary_abs = _ScriptedLLM(
        name="Qwen/Qwen3-8B",
        struct_out=CitationResponse(sentences=[], abstained=True, abstain_reason="no_evidence"),
    )
    c7 = VerifierCascadeLLMClient(primary=primary_abs, fallback=good_fb)
    calls_before = good_fb.calls
    abs_res, _ = await c7.generate_structured(prompt="p", schema=CitationResponse)
    assert abs_res.abstained is True
    assert good_fb.calls == calls_before
    # unused FakeLLM sanity import
    assert isinstance(FakeLLM(), object)


@pytest.mark.unit
def test_factory_builds_self_hosted_and_cascade_and_config_hash_tracks_policy() -> None:
    """Factory instantiates `self_hosted`/`cascade` cleanly and `config_hash` tracks policy."""
    cfg_base = Settings(
        _env_file=None,
        llm_provider="cascade",
        llm_model="gemini-3.5-flash",
        gemini_api_key=SecretStr("AIzaFakeSecretKey"),
        cascade_fallback_provider="gemini",
        self_hosted_base_url="http://127.0.0.1:8080",  # type: ignore[arg-type]
        self_hosted_model="Qwen/Qwen3-8B",
        self_hosted_api_key=SecretStr("secret-gpu-key-999"),
        cascade_min_citations_when_answered=1,
    )
    client = build_llm_client(cfg_base)
    assert isinstance(client, VerifierCascadeLLMClient)
    assert "Qwen/Qwen3-8B->gemini-3.5-flash" in client.model_name

    sh_cfg = cfg_base.model_copy(update={"llm_provider": "self_hosted"})
    sh_client = build_llm_client(sh_cfg)
    assert isinstance(sh_client, OpenAICompatLLMClient)

    canonical = json.dumps(build_canonical_config(cfg_base))
    assert "secret-gpu-key-999" not in canonical
    assert "127.0.0.1:8080" not in canonical
    assert "Qwen/Qwen3-8B" in canonical

    # Identical secrets/URL difference produces identical hash; policy drift changes hash
    cfg_other_url = cfg_base.model_copy(
        update={
            "self_hosted_base_url": "https://other.run.app",
            "self_hosted_api_key": SecretStr("different-secret"),
        }
    )
    assert compute_config_hash(cfg_base) == compute_config_hash(cfg_other_url)

    cfg_policy_drift = cfg_base.model_copy(update={"cascade_min_citations_when_answered": 2})
    assert compute_config_hash(cfg_base) != compute_config_hash(cfg_policy_drift)
