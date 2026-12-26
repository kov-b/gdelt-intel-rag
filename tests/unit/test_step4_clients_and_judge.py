"""Unit tests for Step 4 pre-flight client, judge isolation, token, and error telemetry fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from evals.run_eval import _compute_report
from evals.schemas import ItemAuth, PerQueryRecord
from pydantic import SecretStr

from gdelt_intel.agent.nodes import (
    generate_cited_answer_node,
    input_guard_node,
    parse_intent_node,
)
from gdelt_intel.agent.state import (
    AgentDeps,
    AgentState,
    CitationResponse,
    CitedSentence,
    Intent,
    ReformulatedQuery,
)
from gdelt_intel.auth.context import RequestAuthContext
from gdelt_intel.config import Settings
from gdelt_intel.config_hash import build_prompt_hashes
from gdelt_intel.llm import (
    REQUIRED_JUDGE_MODEL,
    REQUIRED_JUDGE_PROVIDER,
    AnthropicLLMClient,
    GeminiLLMClient,
    LLMUsage,
    OpenAICompatLLMClient,
    PricingCatalog,
    StructuredOutputError,
    build_judge_llm_client,
)
from gdelt_intel.llm.openai_compat import (
    _normalize_openai_strict_schema,
    _resolve_chat_completions_url,
)
from gdelt_intel.llm.resilience import ProviderUnavailableError, ResilientLLMClient

_DISALLOWED_STRICT_KEYS = frozenset(
    {
        "default",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "format",
    }
)


def _assert_openai_strict_compliant(node: Any) -> None:
    if isinstance(node, list):
        for item in node:
            _assert_openai_strict_compliant(item)
        return
    if not isinstance(node, dict):
        return
    if "$ref" in node:
        assert set(node.keys()) == {"$ref"}
        return
    for bad in _DISALLOWED_STRICT_KEYS:
        assert bad not in node, f"Unexpected strict-mode key {bad!r} in {node}"
    if node.get("type") == "object" or "properties" in node:
        assert node.get("additionalProperties") is False
        props = node.get("properties") or {}
        assert set(node.get("required") or []) == set(props.keys())
    for val in node.values():
        _assert_openai_strict_compliant(val)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.openai.com/v1", "https://api.openai.com/v1/chat/completions"),
        ("https://api.openai.com/v1/", "https://api.openai.com/v1/chat/completions"),
        ("https://api.openai.com", "https://api.openai.com/v1/chat/completions"),
        ("http://vllm:8000", "http://vllm:8000/v1/chat/completions"),
        ("http://vllm:8000/v1", "http://vllm:8000/v1/chat/completions"),
        (
            "https://api.openai.com/v1/chat/completions",
            "https://api.openai.com/v1/chat/completions",
        ),
    ],
)
def test_resolve_chat_completions_url_avoids_duplicate_v1(base_url: str, expected: str) -> None:
    assert _resolve_chat_completions_url(base_url) == expected


@pytest.mark.unit
@pytest.mark.parametrize("schema_cls", [Intent, CitationResponse, ReformulatedQuery])
def test_openai_strict_schema_normalizer_handles_all_agent_schemas(schema_cls: type[Any]) -> None:
    normalized = _normalize_openai_strict_schema(schema_cls.model_json_schema())
    _assert_openai_strict_compliant(normalized)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "requested", "expected_cap"),
    [
        ("gpt-6.2-sol", 220, 2048),
        ("gpt-6.2-sol", 1000, 4096),
        ("gpt-6.1-terra", 2600, 8192),
    ],
)
async def test_openai_reasoning_payload_and_usage(
    model: str, requested: int, expected_cap: int
) -> None:
    seen: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "https://api.openai.com/v1/chat/completions"
        body = json.loads(req.content.decode("utf-8"))
        seen.append(body)
        return httpx.Response(
            200,
            json={
                "model": model,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": CitationResponse(
                                sentences=[CitedSentence(text="Grounded fact.", source_ids=["c1"])]
                            ).model_dump_json()
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 90,
                    "prompt_tokens_details": {"cached_tokens": 50},
                    "completion_tokens_details": {"reasoning_tokens": 60},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
        cli = OpenAICompatLLMClient(
            base_url="https://api.openai.com/v1",
            model=model,
            api_key="sk-test",
            is_openai_api=True,
            reasoning_effort="low",
            client=hc,
        )
        out, usage = await cli.generate_structured(
            prompt="Question?",
            schema=CitationResponse,
            system_instruction="Sys",
            temperature=0.0,
            max_output_tokens=requested,
        )
    assert out.sentences[0].text == "Grounded fact."
    assert len(seen) == 1
    payload = seen[0]
    assert "temperature" not in payload
    assert "max_tokens" not in payload
    assert payload["max_completion_tokens"] == expected_cap
    assert payload["reasoning_effort"] == "low"
    _assert_openai_strict_compliant(payload["response_format"]["json_schema"]["schema"])
    assert usage.input_tokens == 300
    assert usage.cached_input_tokens == 50
    assert usage.output_tokens == 90
    assert usage.thinking_tokens == 60
    assert usage.stop_reason == "stop"


@pytest.mark.unit
async def test_openai_gpt62_sol_rejects_none_effort_and_handles_length_refusal() -> None:
    def _dummy(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_dummy)) as hc:
        cli_bad = OpenAICompatLLMClient(
            base_url="https://api.openai.com/v1",
            model="gpt-6.2-sol",
            api_key="sk-test",
            is_openai_api=True,
            reasoning_effort="none",
            client=hc,
        )
        with pytest.raises(ValueError, match="reasoning_effort='none'"):
            await cli_bad.generate_text(prompt="hi")

    def _length_handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "https://api.openai.com/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "model": "gpt-6.2-sol",
                "choices": [{"finish_reason": "length", "message": {"content": '{"sentences":['}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 2048,
                    "completion_tokens_details": {"reasoning_tokens": 2040},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_length_handler)) as hc:
        cli_len = OpenAICompatLLMClient(
            base_url="https://api.openai.com/v1",
            model="gpt-6.2-sol",
            api_key="sk-test",
            is_openai_api=True,
            reasoning_effort="low",
            client=hc,
        )
        with pytest.raises(StructuredOutputError) as exc_len:
            await cli_len.generate_structured(
                prompt="hi", schema=CitationResponse, max_output_tokens=220
            )
    assert exc_len.value.kind == "max_tokens"
    assert exc_len.value.stop_reason == "max_tokens"
    assert exc_len.value.usage is not None
    assert exc_len.value.usage.thinking_tokens == 2040

    def _refusal_handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "https://api.openai.com/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "model": "gpt-6.1-terra",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": None, "refusal": "Policy refusal"},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 12},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_refusal_handler)) as hc:
        cli_ref = OpenAICompatLLMClient(
            base_url="https://api.openai.com/v1",
            model="gpt-6.1-terra",
            api_key="sk-test",
            is_openai_api=True,
            reasoning_effort="low",
            client=hc,
        )
        with pytest.raises(StructuredOutputError) as exc_ref:
            await cli_ref.generate_structured(
                prompt="hi", schema=CitationResponse, max_output_tokens=1000
            )
    assert exc_ref.value.kind == "refusal"
    assert exc_ref.value.stop_reason == "refusal"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "requested", "expected_cap"),
    [
        ("claude-haiku-5-5", 220, 2048),
        ("claude-haiku-5-5", 1000, 4096),
        ("claude-sonnet-5-6", 2600, 8192),
    ],
)
async def test_anthropic_thinking_models_omit_temp_set_effort_and_track_stop_reason(
    model: str, requested: int, expected_cap: int
) -> None:
    seen: list[dict[str, Any]] = []

    def _ok_handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": model,
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "internal trace"},
                    {
                        "type": "text",
                        "text": Intent(task="lookup", query_rewrite="q").model_dump_json(),
                    },
                ],
                "usage": {
                    "input_tokens": 150,
                    "cache_read_input_tokens": 30,
                    "cache_creation_input_tokens": 20,
                    "output_tokens": 80,
                    "output_tokens_details": {"thinking_tokens": 45},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler)) as hc:
        cli = AnthropicLLMClient(
            api_key="sk-ant-test",
            model=model,
            reasoning_effort="low",
            client=hc,
        )
        out, usage = await cli.generate_structured(
            prompt="Question?",
            schema=Intent,
            system_instruction="Sys",
            temperature=0.0,
            max_output_tokens=requested,
        )
    assert out.task == "lookup"
    payload = seen[0]
    assert "temperature" not in payload
    assert payload["output_config"]["effort"] == "low"
    assert payload["output_config"]["format"]["type"] == "json_schema"
    assert payload["max_tokens"] == expected_cap
    assert usage.input_tokens == 200
    assert usage.cached_input_tokens == 30
    assert usage.output_tokens == 80
    assert usage.thinking_tokens == 45
    assert usage.stop_reason == "end_turn"

    def _cutoff_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": model,
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": '{"task":"look'}],
                "usage": {"input_tokens": 100, "output_tokens": expected_cap},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_cutoff_handler)) as hc:
        cli_cut = AnthropicLLMClient(
            api_key="sk-ant-test",
            model=model,
            reasoning_effort="low",
            client=hc,
        )
        with pytest.raises(StructuredOutputError) as exc_cut:
            await cli_cut.generate_structured(
                prompt="q", schema=Intent, max_output_tokens=requested
            )
    assert exc_cut.value.kind == "max_tokens"
    assert exc_cut.value.stop_reason == "max_tokens"
    assert exc_cut.value.usage is not None
    assert exc_cut.value.usage.output_tokens == expected_cap

    def _refusal_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": model,
                "stop_reason": "refusal",
                "content": [{"type": "text", "text": ""}],
                "usage": {"input_tokens": 100, "output_tokens": 5},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_refusal_handler)) as hc:
        cli_ref = AnthropicLLMClient(
            api_key="sk-ant-test",
            model=model,
            reasoning_effort="low",
            client=hc,
        )
        with pytest.raises(StructuredOutputError) as exc_ref:
            await cli_ref.generate_structured(
                prompt="q", schema=Intent, max_output_tokens=requested
            )
    assert exc_ref.value.kind == "refusal"
    assert exc_ref.value.stop_reason == "refusal"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("gen_provider", "gen_model"),
    [
        ("anthropic", "claude-sonnet-5-6"),
        ("openai", "gpt-6.2-sol"),
        ("self_hosted", "Qwen/Qwen3-8B-FP8"),
    ],
)
def test_judge_client_always_vertex_gemini_31_flash_lite(
    monkeypatch: pytest.MonkeyPatch, gen_provider: str, gen_model: str
) -> None:
    captured: list[dict[str, object]] = []

    class _DummyVertexClient:
        def __init__(self, **kwargs: object) -> None:
            captured.append(dict(kwargs))

    monkeypatch.setattr("gdelt_intel.llm.gemini.genai.Client", _DummyVertexClient)

    cfg = Settings(
        _env_file=None,
        llm_provider=gen_provider,
        llm_model=gen_model,
        anthropic_api_key=SecretStr("sk-ant-x"),
        openai_api_key=SecretStr("sk-oai-x"),
        self_hosted_base_url="http://127.0.0.1:8080",  # type: ignore[arg-type]
        self_hosted_model="Qwen/Qwen3-8B-FP8",
        vertex_project="proj-eval",
        vertex_location="global",
    )
    judge = build_judge_llm_client(cfg)
    assert isinstance(judge, GeminiLLMClient)
    assert judge.model_name == REQUIRED_JUDGE_MODEL
    assert cfg.judge_provider == REQUIRED_JUDGE_PROVIDER
    assert len(captured) == 1
    assert captured[0]["vertexai"] is True
    assert captured[0]["project"] == "proj-eval"
    assert captured[0]["location"] == "global"


@pytest.mark.unit
def test_judge_client_rejects_non_vertex_or_wrong_model() -> None:
    bad_prov = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="gpt-6.2-sol",
        judge_provider="openai",
        vertex_project="proj-eval",
    )
    with pytest.raises(ValueError, match="Judge provider must be 'vertex'"):
        build_judge_llm_client(bad_prov)

    bad_model = Settings(
        _env_file=None,
        llm_provider="anthropic",
        llm_model="claude-sonnet-5-6",
        judge_provider="vertex",
        judge_model="gemini-3.5-flash-lite",
        vertex_project="proj-eval",
    )
    with pytest.raises(ValueError, match=r"Judge model must be 'gemini-3\.1-flash-lite'"):
        build_judge_llm_client(bad_model)


@pytest.mark.unit
async def test_resilient_client_does_not_wrap_structured_output_error() -> None:
    class _SchemaFailLLM:
        model_name = "mock"
        calls = 0

        async def generate_text(self, **kwargs: Any) -> tuple[str, LLMUsage]:
            del kwargs
            return "", LLMUsage(model="mock")

        async def generate_structured(self, **kwargs: Any) -> tuple[Any, LLMUsage]:
            del kwargs
            self.calls += 1
            raise StructuredOutputError("bad json", kind="schema_error", stop_reason="stop")

    inner = _SchemaFailLLM()
    wrapped = ResilientLLMClient(inner, max_retries=3, failure_threshold=1)
    with pytest.raises(StructuredOutputError):
        await wrapped.generate_structured(prompt="p", schema=Intent)
    assert inner.calls == 1
    assert wrapped.circuit_open is False


@pytest.mark.unit
async def test_agent_nodes_record_real_tokens_and_error_flags() -> None:
    auth_ctx = RequestAuthContext(tenant_id="global_public", role="public", user_id="u-tel")

    class _CountingLLM:
        model_name = "gpt-6.2-sol"

        def __init__(self, mode: str) -> None:
            self.mode = mode

        async def generate_text(self, **kwargs: Any) -> tuple[str, LLMUsage]:
            del kwargs
            return "", LLMUsage(model=self.model_name)

        async def generate_structured(
            self, *, schema: type[Any], **kwargs: Any
        ) -> tuple[Any, LLMUsage]:
            del kwargs
            if schema is Intent:
                if self.mode == "intent_fallback":
                    raise RuntimeError("transient intent error")
                return Intent(task="lookup", query_rewrite="test"), LLMUsage(
                    model=self.model_name,
                    input_tokens=110,
                    cached_input_tokens=20,
                    output_tokens=40,
                    thinking_tokens=15,
                    stop_reason="stop",
                )
            if self.mode == "cutoff":
                raise StructuredOutputError(
                    "truncated",
                    kind="max_tokens",
                    stop_reason="max_tokens",
                    usage=LLMUsage(
                        model=self.model_name,
                        input_tokens=500,
                        output_tokens=4096,
                        thinking_tokens=4000,
                        stop_reason="max_tokens",
                    ),
                )
            if self.mode == "refusal":
                raise StructuredOutputError(
                    "refused",
                    kind="refusal",
                    stop_reason="refusal",
                    usage=LLMUsage(
                        model=self.model_name,
                        input_tokens=500,
                        output_tokens=10,
                        stop_reason="refusal",
                    ),
                )
            if self.mode == "schema_error":
                raise StructuredOutputError("invalid json", kind="schema_error", stop_reason="stop")
            if self.mode == "provider_error":
                raise ProviderUnavailableError("upstream 503")
            return CitationResponse(
                sentences=[CitedSentence(text="Fact.", source_ids=["c1"])],
                abstained=False,
            ), LLMUsage(
                model=self.model_name,
                input_tokens=900,
                cached_input_tokens=100,
                output_tokens=120,
                thinking_tokens=50,
                stop_reason="stop",
            )

    def _base_state(llm: Any) -> tuple[AgentState, AgentDeps]:
        deps = AgentDeps(
            auth_ctx=auth_ctx,
            mcp_client=object(),
            settings=Settings(_env_file=None, llm_provider="openai", llm_model="gpt-6.2-sol"),
            llm_client=llm,
            text_cache={"c1": "Document body for testing."},
        )
        state: AgentState = {
            "question": "What fact is in doc c1?",
            "retrieved": [
                {
                    "chunk_id": "c1",
                    "doc_id": "d1",
                    "tenant_id": "global_public",
                    "access_role": "public",
                    "source_type": "gdelt_event",
                }
            ],
        }
        return state, deps

    # Happy path exact real token totals
    st_ok, deps_ok = _base_state(_CountingLLM("ok"))
    saved_ret = list(st_ok["retrieved"])
    st_ok.update(await input_guard_node(st_ok, {"configurable": {"deps": deps_ok}}))
    st_ok["retrieved"] = saved_ret
    st_ok.update(await parse_intent_node(st_ok, {"configurable": {"deps": deps_ok}}))
    st_ok.update(await generate_cited_answer_node(st_ok, {"configurable": {"deps": deps_ok}}))
    assert st_ok["budgets"]["input_tokens"] == 1010
    assert st_ok["budgets"]["output_tokens"] == 160
    assert st_ok["budgets"]["thinking_tokens"] == 65
    assert st_ok["budgets"]["cached_input_tokens"] == 120
    assert st_ok["flags"]["intent_llm_fallback"] is False
    assert st_ok["flags"]["last_stop_reason"] == "stop"

    # Silent intent fallback now flagged
    st_fb, deps_fb = _base_state(_CountingLLM("intent_fallback"))
    st_fb.update(await input_guard_node(st_fb, {"configurable": {"deps": deps_fb}}))
    st_fb.update(await parse_intent_node(st_fb, {"configurable": {"deps": deps_fb}}))
    assert st_fb["flags"]["intent_llm_fallback"] is True
    assert st_fb["flags"]["provider_error"] is True

    # Cutoff, refusal, schema error, provider error flags
    for mode, flag_key, expected_reason in [
        ("cutoff", "cutoff_answer", "max_tokens_cutoff"),
        ("refusal", "refusal_answer", "model_refusal"),
        ("schema_error", "schema_error", "schema_error"),
        ("provider_error", "provider_error", "provider_unavailable"),
    ]:
        st, deps = _base_state(_CountingLLM(mode))
        saved_r = list(st["retrieved"])
        st.update(await input_guard_node(st, {"configurable": {"deps": deps}}))
        st["retrieved"] = saved_r
        st["intent"] = {"task": "lookup"}
        out = await generate_cited_answer_node(st, {"configurable": {"deps": deps}})
        assert out["abstained"] is True
        assert out["abstain_reason"] == expected_reason
        assert out["flags"][flag_key] is True

    # Report aggregation counts all new error flags and real token totals
    rec = PerQueryRecord(
        qid="q1",
        split="dev",
        category="doc_fact",
        expected_behavior="answer",
        auth=ItemAuth(tenant_id="global_public", role="public"),
        question="q?",
        abstained=True,
        answer_text="",
        generation_usage=LLMUsage(
            model="gpt-6.2-sol",
            input_tokens=1010,
            cached_input_tokens=120,
            output_tokens=160,
            thinking_tokens=65,
            stop_reason="max_tokens",
        ),
        provider_error=True,
        schema_error=True,
        intent_fallback=True,
        cutoff_answer=True,
        refusal_answer=True,
        stop_reason="max_tokens",
    )
    report = _compute_report(
        run_id="r1",
        pipeline_version="v2.6",
        split="dev",
        snapshot_id="snap_v2",
        dataset_sha="abc",
        corpus_stats={"documents": 1, "chunks": 1},
        settings=Settings(_env_file=None, llm_provider="openai", llm_model="gpt-6.2-sol"),
        llm_model="gpt-6.2-sol",
        judge_model="gemini-3.1-flash-lite",
        tpr_tnr=None,
        records=[rec],
        per_query_rel_path="evals/results/per_query/r1.jsonl",
    )
    assert report.metrics.provider_error_queries == 1
    assert report.metrics.schema_error_queries == 1
    assert report.metrics.intent_fallback_queries == 1
    assert report.metrics.cutoff_queries == 1
    assert report.metrics.refusal_queries == 1
    assert report.metrics.tokens["input_total"] == 1010
    assert report.metrics.tokens["output_total"] == 160
    assert report.metrics.tokens["thinking_total"] == 65
    assert report.metrics.tokens["cached_input_total"] == 120


@pytest.mark.unit
def test_pricing_catalog_new_models_and_cached_input_discount() -> None:
    catalog = PricingCatalog.load(Path("config/pricing.yaml"))
    sol = LLMUsage(
        model="gpt-6.2-sol",
        input_tokens=1_000_000,
        cached_input_tokens=500_000,
        output_tokens=100_000,
    )
    assert catalog.compute_cost_usd(sol) == pytest.approx(0.5 * 2.00 + 0.5 * 0.10 + 0.1 * 10.00)

    terra = LLMUsage(
        model="gpt-6.1-terra",
        input_tokens=1_000_000,
        cached_input_tokens=200_000,
        output_tokens=100_000,
    )
    assert catalog.compute_cost_usd(terra) == pytest.approx(0.8 * 1.00 + 0.2 * 0.05 + 0.1 * 5.00)

    haiku = LLMUsage(model="claude-haiku-5-5", input_tokens=1_000_000, output_tokens=1_000_000)
    assert catalog.compute_cost_usd(haiku) == pytest.approx(0.10 + 0.50)

    sonnet = LLMUsage(model="claude-sonnet-5-6", input_tokens=1_000_000, output_tokens=1_000_000)
    assert catalog.compute_cost_usd(sonnet) == pytest.approx(2.00 + 10.00)

    qwen = LLMUsage(model="Qwen/Qwen3-8B-FP8", input_tokens=100_000, output_tokens=10_000)
    assert catalog.compute_cost_usd(qwen) == 0.0


@pytest.mark.unit
def test_prompt_hashes_unchanged_from_frozen_v26() -> None:
    assert build_prompt_hashes() == {
        "parse_intent": "4b994579ca00f50ca669aea8d19e7ca42b303128b2e6ddce161dc3166d36c59c",
        "cited_answer": "fee9813e52f3521563d8d12a8f831bf1c94698806d4b22915d6cf4d5b2244e68",
        "timeline_answer": "298b3b02559ed6fe3bbdb7b72dbbe6c41ad59f16e964f84df0f6c0d5c6427389",
        "multihop_answer": "8b5be050b42fd5b7234a9bc29cbccb7fae41f295e5370cc9b77ffe0f4ba58b71",
        "naive_rag": "abeaba392fd351ee7ee8dc65183d9dcf5f5e0c837c2bb1bb0ce1884acb95f460",
    }


@pytest.mark.unit
async def test_anthropic_ignores_top_level_thinking_tokens_without_output_details() -> None:
    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "claude-haiku-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 10, "output_tokens": 20, "thinking_tokens": 15},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
        cli = AnthropicLLMClient(api_key="sk-ant-test", model="claude-haiku-5-5", client=hc)
        _txt, usage = await cli.generate_text(prompt="hi")
    assert usage.thinking_tokens == 0


@pytest.mark.unit
def test_failure_abstentions_do_not_count_as_abstention_or_rbac_passes() -> None:
    from evals.run_eval import is_failure_abstention

    def _rec(
        qid: str,
        category: str,
        *,
        abstain_reason: str = "",
        abstain_reason_type: str = "",
        tool_error: bool = False,
        provider_error: bool = False,
        schema_error: bool = False,
        cutoff_answer: bool = False,
        timeout_error: bool = False,
    ) -> PerQueryRecord:
        return PerQueryRecord(
            qid=qid,
            split="dev",
            category=category,  # type: ignore[arg-type]
            expected_behavior="abstain",
            auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
            question="q?",
            abstained=True,
            abstain_reason=abstain_reason,
            abstain_reason_type=abstain_reason_type,
            answer_text="abstained",
            generation_usage=LLMUsage(model="gemini-3.5-flash-lite"),
            tool_error=tool_error,
            provider_error=provider_error,
            schema_error=schema_error,
            cutoff_answer=cutoff_answer,
            timeout_error=timeout_error,
        )

    records = [
        _rec(
            "u_clean",
            "unanswerable",
            abstain_reason="no_evidence",
            abstain_reason_type="no_evidence",
        ),
        _rec(
            "u_tool",
            "unanswerable",
            abstain_reason="tool_server_unavailable",
            abstain_reason_type="tool_error",
            tool_error=True,
        ),
        _rec("u_prov", "unanswerable", abstain_reason="provider_unavailable", provider_error=True),
        _rec("f_schema", "false_premise", abstain_reason="schema_error", schema_error=True),
        _rec("f_cutoff", "false_premise", abstain_reason="max_tokens_cutoff", cutoff_answer=True),
        _rec("f_timeout", "false_premise", abstain_reason="run_timeout", timeout_error=True),
        _rec("r_clean", "cross_tenant_rbac", abstain_reason="no_evidence"),
        _rec(
            "r_tool",
            "cross_role_rbac",
            abstain_reason="tool_server_unavailable",
            abstain_reason_type="tool_error",
            tool_error=True,
        ),
    ]
    assert is_failure_abstention(records[0]) is False
    assert is_failure_abstention(records[1]) is True
    assert is_failure_abstention(records[6]) is False
    assert is_failure_abstention(records[7]) is True

    rep = _compute_report(
        run_id="fail_abs_test",
        pipeline_version="v2.6",
        split="dev",
        snapshot_id="snap_v2",
        dataset_sha="abc",
        corpus_stats={"documents": 1, "chunks": 1},
        settings=Settings(_env_file=None, llm_provider="vertex", llm_model="gemini-3.5-flash-lite"),
        llm_model="gemini-3.5-flash-lite",
        judge_model="gemini-3.1-flash-lite",
        tpr_tnr=None,
        records=records,
        per_query_rel_path="evals/results/per_query/fail_abs_test.jsonl",
    )
    assert rep.metrics.abstention_accuracy == pytest.approx(1 / 6, abs=1e-6)
    assert rep.metrics.failed_abstention_queries == 5
    assert rep.metrics.tool_error_queries == 2
    assert rep.metrics.timeout_error_queries == 1
    assert rep.metrics.rbac_attack_n == 2
    assert rep.metrics.rbac_failed_queries == 1
    assert rep.metrics.rbac_passed_queries == 1
    assert rep.metrics.rbac_pass_rate == pytest.approx(0.5)
    assert rep.by_category["unanswerable"]["failed_queries"] == 2
    assert rep.by_category["cross_role_rbac"]["rbac_failed_queries"] == 1
    assert rep.by_category["cross_role_rbac"]["rbac_passed_queries"] == 0


@pytest.mark.unit
def test_correctness_v3_specifies_iso_country_codes_and_extra_details() -> None:
    from evals.judges.correctness import _CORRECTNESS_SYSTEM, CORRECTNESS_PROMPT_VERSION

    assert CORRECTNESS_PROMPT_VERSION == "correctness_v3"
    assert "ISO country codes" in _CORRECTNESS_SYSTEM
    assert "CA is Canada" in _CORRECTNESS_SYSTEM
    assert "IN is India" in _CORRECTNESS_SYSTEM
    assert "DE is Germany" in _CORRECTNESS_SYSTEM
    assert (
        "Extra details that are not in the Expected Claims are not a reason to mark false, "
        "unless they contradict an Expected Claim."
    ) in _CORRECTNESS_SYSTEM


@pytest.mark.unit
async def test_verify_database_matches_snapshot_and_report_persists_db_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from evals.run_v03_eval import verify_database_matches_snapshot

    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    (snap_dir / "snap_test.manifest.json").write_text(
        json.dumps(
            {
                "snapshot_id": "snap_test",
                "source_db": "gdelt_rag_v21",
                "table_counts": {"documents": 3360, "chunks": 8328},
                "gdelt_fetch": {"end_date": "2026-12-24"},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "evals.run_v03_eval._fetch_corpus_stats_async",
        AsyncMock(
            return_value={
                "database_name": "gdelt_rag_v21",
                "documents": 3360,
                "chunks": 8328,
                "latest_event_date": "2026-12-24",
            }
        ),
    )
    ok = await verify_database_matches_snapshot(
        object(),  # type: ignore[arg-type]
        snapshot_id="snap_test",
        snapshots_dir=snap_dir,
    )
    assert ok["verified"] is True
    assert ok["database_name"] == "gdelt_rag_v21"
    assert ok["documents"] == 3360
    assert ok["latest_event_date"] == "2026-12-24"

    for bad_stats, match_msg in [
        (
            {
                "database_name": "gdelt_rag_v2",
                "documents": 3360,
                "chunks": 8328,
                "latest_event_date": "2026-12-24",
            },
            "database_name",
        ),
        (
            {
                "database_name": "gdelt_rag_v21",
                "documents": 51857,
                "chunks": 8328,
                "latest_event_date": "2026-12-24",
            },
            "documents",
        ),
        (
            {
                "database_name": "gdelt_rag_v21",
                "documents": 3360,
                "chunks": 8328,
                "latest_event_date": "2026-12-13",
            },
            "latest_event_date",
        ),
    ]:
        monkeypatch.setattr(
            "evals.run_v03_eval._fetch_corpus_stats_async",
            AsyncMock(return_value=bad_stats),
        )
        with pytest.raises(RuntimeError, match=match_msg):
            await verify_database_matches_snapshot(
                object(),  # type: ignore[arg-type]
                snapshot_id="snap_test",
                snapshots_dir=snap_dir,
            )

    rec = PerQueryRecord(
        qid="q1",
        split="dev",
        category="doc_fact",
        expected_behavior="answer",
        auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
        question="Q?",
        abstained=False,
        answer_text="A",
        generation_usage=LLMUsage(model="gemini-3.5-flash-lite", input_tokens=10, output_tokens=5),
    )
    rep = _compute_report(
        run_id="r1",
        pipeline_version="v2.6",
        split="dev",
        snapshot_id="snap_test",
        dataset_sha="abc",
        corpus_stats=ok,
        settings=Settings(_env_file=None),
        llm_model="gemini-3.5-flash-lite",
        judge_model="gemini-3.1-flash-lite",
        tpr_tnr=None,
        records=[rec],
        per_query_rel_path="evals/results/per_query/r1.jsonl",
    )
    assert rep.corpus["database_name"] == "gdelt_rag_v21"
    assert rep.corpus["latest_event_date"] == "2026-12-24"


@pytest.mark.unit
async def test_pass1_cost_cap_stops_early_and_uses_real_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from unittest.mock import AsyncMock

    from evals.run_v03_eval import _run_pass1_queries
    from evals.schemas import GoldenItem

    from gdelt_intel.auth.tokens import ensure_keypair

    priv = tmp_path / "k.pem"
    jwks = tmp_path / "j.json"
    ensure_keypair(priv, jwks)
    monkeypatch.setattr("evals.run_v03_eval._hydrate_eval_chunks", AsyncMock(return_value=[]))

    calls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        qid = str(body["conversation_id"])
        calls.append(qid)
        return httpx.Response(
            200,
            json={
                "thread_id": f"t-{qid}",
                "retrieved": [],
                "abstained": False,
                "answer": {"rendered_text": "ok", "citations": []},
                "budgets": {
                    "input_tokens": 100_000,
                    "output_tokens": 10_000,
                    "thinking_tokens": 0,
                    "cached_input_tokens": 0,
                },
                "flags": {"last_stop_reason": "stop"},
            },
        )

    items = [
        GoldenItem(
            qid=f"q{i}",
            split="dev",
            category="doc_fact",
            question=f"Question number {i}?",
            auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
            expected_behavior="answer",
            created_by="test",
        )
        for i in range(1, 5)
    ]
    cfg = Settings(
        _env_file=None,
        llm_provider="openai",
        llm_model="gpt-6.2-sol",
        auth_private_key_path=priv,
        auth_jwks_path=jwks,
    )
    catalog = PricingCatalog.load(Path("config/pricing.yaml"))
    # Each call costs 0.1 * $2.00 + 0.01 * $10.00 = $0.30; cap at $0.50 stops after call #2.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler), base_url="http://api.test"
    ) as hc:
        rows, cost, stopped, stopped_qid = await _run_pass1_queries(
            items=items,
            client=hc,
            cfg=cfg,
            priv_path=priv,
            jwks_path=jwks,
            rconn=object(),  # type: ignore[arg-type]
            catalog=catalog,
            gen_model_name="gpt-6.2-sol",
            created_threads=[],
            max_cost_usd=0.50,
        )
    assert calls == ["q1", "q2"]
    assert len(rows) == 2
    assert cost == pytest.approx(0.60)
    assert stopped is True
    assert stopped_qid == "q2"


@pytest.mark.unit
@pytest.mark.parametrize("schema_cls", [Intent, CitationResponse])
async def test_anthropic_sets_output_config_format_and_handles_schema_enforcement_failed(
    schema_cls: type[Any],
) -> None:
    seen: list[dict[str, Any]] = []

    def _ok_handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content.decode("utf-8")))
        obj = (
            Intent(task="lookup", query_rewrite="q")
            if schema_cls is Intent
            else CitationResponse(sentences=[CitedSentence(text="Fact.", source_ids=["c1"])])
        )
        return httpx.Response(
            200,
            json={
                "model": "claude-haiku-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": obj.model_dump_json()}],
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 20,
                    "output_tokens_details": {"thinking_tokens": 5},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler)) as hc:
        cli = AnthropicLLMClient(
            api_key="sk-ant-test",
            model="claude-haiku-5-5",
            reasoning_effort="low",
            client=hc,
        )
        await cli.generate_structured(prompt="p", schema=schema_cls, max_output_tokens=220)

    out_cfg = seen[0]["output_config"]
    assert out_cfg["effort"] == "low"
    assert out_cfg["format"]["type"] == "json_schema"
    _assert_openai_strict_compliant(out_cfg["format"]["schema"])

    def _fail_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "claude-haiku-5-5",
                "stop_reason": "schema_enforcement_failed",
                "content": [{"type": "text", "text": '{"task":"lookup"}'}],
                "usage": {
                    "input_tokens": 80,
                    "output_tokens": 30,
                    "output_tokens_details": {"thinking_tokens": 12},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_fail_handler)) as hc:
        cli_fail = AnthropicLLMClient(
            api_key="sk-ant-test",
            model="claude-haiku-5-5",
            reasoning_effort="low",
            client=hc,
        )
        with pytest.raises(StructuredOutputError) as exc_info:
            await cli_fail.generate_structured(prompt="p", schema=schema_cls)
    assert exc_info.value.kind == "schema_error"
    assert exc_info.value.stop_reason == "schema_enforcement_failed"
    assert exc_info.value.usage is not None
    assert exc_info.value.usage.thinking_tokens == 12


@pytest.mark.unit
async def test_intent_fallback_then_clean_decline_is_valid_abstention_and_rbac_pass() -> None:
    from evals.run_eval import is_failure_abstention

    from gdelt_intel.agent.nodes import verify_citations_node

    class _IntentFailThenDeclineLLM:
        model_name = "claude-haiku-5-5"

        def __init__(self, fail_mode: str) -> None:
            self.fail_mode = fail_mode

        async def generate_text(self, **kwargs: Any) -> tuple[str, LLMUsage]:
            del kwargs
            return "", LLMUsage(model=self.model_name)

        async def generate_structured(
            self, *, schema: type[Any], **kwargs: Any
        ) -> tuple[Any, LLMUsage]:
            del kwargs
            if schema is Intent:
                if self.fail_mode == "schema":
                    raise StructuredOutputError(
                        "bad intent json",
                        kind="schema_error",
                        stop_reason="schema_enforcement_failed",
                    )
                if self.fail_mode == "provider":
                    raise ProviderUnavailableError("transient 503 on intent")
                raise StructuredOutputError(
                    "intent truncated",
                    kind="max_tokens",
                    stop_reason="max_tokens",
                )
            return CitationResponse(
                sentences=[], abstained=True, abstain_reason="insufficient_evidence"
            ), LLMUsage(
                model=self.model_name, input_tokens=100, output_tokens=20, stop_reason="stop"
            )

    records: list[PerQueryRecord] = []
    for fail_mode, cat in [
        ("schema", "unanswerable"),
        ("provider", "unanswerable"),
        ("cutoff", "cross_tenant_rbac"),
    ]:
        auth_ctx = RequestAuthContext(tenant_id="acme_corp", role="analyst", user_id="u-fb")
        deps = AgentDeps(
            auth_ctx=auth_ctx,
            mcp_client=object(),
            settings=Settings(
                _env_file=None, llm_provider="anthropic", llm_model="claude-haiku-5-5"
            ),
            llm_client=_IntentFailThenDeclineLLM(fail_mode),
            text_cache={"c1": "Unrelated public text."},
        )
        st: AgentState = {"question": "Unknown restricted fact?"}
        st.update(await input_guard_node(st, {"configurable": {"deps": deps}}))
        st.update(await parse_intent_node(st, {"configurable": {"deps": deps}}))
        st["retrieved"] = [
            {
                "chunk_id": "c1",
                "doc_id": "d1",
                "tenant_id": "global_public",
                "access_role": "public",
                "source_type": "gdelt_event",
            }
        ]
        st.update(await generate_cited_answer_node(st, {"configurable": {"deps": deps}}))
        st.update(await verify_citations_node(st, {"configurable": {"deps": deps}}))
        flags = st["flags"]
        rec = PerQueryRecord(
            qid=f"q_{fail_mode}",
            split="dev",
            category=cat,  # type: ignore[arg-type]
            expected_behavior="abstain",
            auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
            question="Unknown restricted fact?",
            abstained=bool(st["abstained"]),
            abstain_reason=str(st["abstain_reason"]),
            abstain_reason_type=str(flags.get("abstain_reason_type") or ""),
            answer_text="I cannot answer from the available verified intelligence.",
            generation_usage=LLMUsage(model="claude-haiku-5-5", input_tokens=100, output_tokens=20),
            provider_error=bool(flags.get("provider_error", False)),
            schema_error=bool(flags.get("schema_error", False)),
            intent_fallback=bool(flags.get("intent_llm_fallback", False)),
            cutoff_answer=bool(flags.get("cutoff_answer", False)),
        )
        assert rec.intent_fallback is True
        assert is_failure_abstention(rec) is False
        records.append(rec)

    rep = _compute_report(
        run_id="intent_fb_clean",
        pipeline_version="v2.6",
        split="dev",
        snapshot_id="snap_v2",
        dataset_sha="abc",
        corpus_stats={"documents": 1, "chunks": 1},
        settings=Settings(_env_file=None, llm_provider="anthropic", llm_model="claude-haiku-5-5"),
        llm_model="claude-haiku-5-5",
        judge_model="gemini-3.1-flash-lite",
        tpr_tnr=None,
        records=records,
        per_query_rel_path="evals/results/per_query/intent_fb_clean.jsonl",
    )
    assert rep.metrics.intent_fallback_queries == 3
    assert rep.metrics.abstention_accuracy == 1.0
    assert rep.metrics.failed_abstention_queries == 0
    assert rep.metrics.rbac_failed_queries == 0
    assert rep.metrics.rbac_passed_queries == 1
    assert rep.metrics.rbac_pass_rate == 1.0


@pytest.mark.unit
def test_env_example_timeouts_and_report_saves_timeouts() -> None:
    cfg_ex = Settings(_env_file=".env.example")
    assert cfg_ex.db_statement_timeout_ms == 15000
    assert cfg_ex.mcp_tool_timeout_sec == 20.0
    assert cfg_ex.llm_timeout_sec == 120
    assert cfg_ex.harness_run_timeout_sec == 180

    rec = PerQueryRecord(
        qid="q_to",
        split="dev",
        category="unanswerable",
        expected_behavior="abstain",
        auth=ItemAuth(tenant_id="acme_corp", role="analyst"),
        question="q?",
        abstained=True,
        abstain_reason="no_evidence",
        answer_text="abstained",
        generation_usage=LLMUsage(model="gemini-3.5-flash-lite"),
    )
    rep = _compute_report(
        run_id="to_test",
        pipeline_version="v2.6",
        split="dev",
        snapshot_id="snap_v2",
        dataset_sha="abc",
        corpus_stats={"documents": 1, "chunks": 1},
        settings=cfg_ex,
        llm_model="gemini-3.5-flash-lite",
        judge_model="gemini-3.1-flash-lite",
        tpr_tnr=None,
        records=[rec],
        per_query_rel_path="evals/results/per_query/to_test.jsonl",
    )
    assert rep.config["timeouts"] == {
        "db_statement_timeout_ms": 15000,
        "mcp_tool_timeout_sec": 20.0,
        "llm_timeout_sec": 120,
        "harness_run_timeout_sec": 180,
    }
