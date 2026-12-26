"""Provider factory building Gemini, Vertex, OpenAI, Anthropic, Ollama, or Cascade clients."""

from __future__ import annotations

from gdelt_intel.config import Settings
from gdelt_intel.llm.anthropic import AnthropicLLMClient
from gdelt_intel.llm.base import LLMClient
from gdelt_intel.llm.cache import EvalDiskCache
from gdelt_intel.llm.cascade import CascadePolicy, VerifierCascadeLLMClient
from gdelt_intel.llm.gemini import GeminiLLMClient
from gdelt_intel.llm.ollama import OllamaLLMClient
from gdelt_intel.llm.openai_compat import OpenAICompatLLMClient

REQUIRED_JUDGE_PROVIDER = "vertex"
REQUIRED_JUDGE_MODEL = "gemini-3.1-flash-lite"


def build_judge_llm_client(settings: Settings) -> GeminiLLMClient:
    """Build the isolated evaluation judge client; always Vertex `gemini-3.1-flash-lite`."""
    provider = settings.judge_provider.strip().lower()
    model = (settings.judge_model or REQUIRED_JUDGE_MODEL).strip()
    if provider != REQUIRED_JUDGE_PROVIDER:
        raise ValueError(
            f"Judge provider must be {REQUIRED_JUDGE_PROVIDER!r}, got {settings.judge_provider!r}"
        )
    if model != REQUIRED_JUDGE_MODEL:
        raise ValueError(f"Judge model must be {REQUIRED_JUDGE_MODEL!r}, got {model!r}")
    project = (settings.vertex_project or settings.gcp_project_id or "").strip()
    location = (settings.vertex_location or settings.gcp_region or "us-central1").strip()
    cache = EvalDiskCache(
        enabled=settings.eval_llm_cache,
        cache_dir=settings.eval_llm_cache_dir,
    )
    return GeminiLLMClient(
        model=REQUIRED_JUDGE_MODEL,
        temperature=0.0,
        timeout_sec=settings.llm_timeout_sec,
        max_retries=settings.llm_max_retries,
        cache=cache,
        vertexai=True,
        project=project,
        location=location,
    )


def _build_self_hosted_client(settings: Settings, cache: EvalDiskCache) -> OpenAICompatLLMClient:
    if settings.self_hosted_base_url is None:
        raise ValueError("SELF_HOSTED_BASE_URL must be configured for self_hosted/cascade mode")
    model_id = settings.self_hosted_model or settings.llm_model
    if not model_id:
        raise ValueError("SELF_HOSTED_MODEL (or LLM_MODEL) must be configured for self_hosted mode")
    api_key = (
        settings.self_hosted_api_key.get_secret_value()
        if settings.self_hosted_api_key is not None
        else None
    )
    return OpenAICompatLLMClient(
        base_url=str(settings.self_hosted_base_url),
        model=model_id,
        api_key=api_key,
        temperature=settings.llm_temperature,
        timeout_sec=settings.llm_timeout_sec,
        max_retries=settings.llm_max_retries,
        constrained_decoding=settings.self_hosted_constrained_decoding,
        use_iam_id_token=settings.self_hosted_use_iam_id_token,
        cache=cache,
    )


def build_llm_client(
    settings: Settings,
    *,
    model_override: str | None = None,
) -> LLMClient:
    """Instantiate configured `LLMClient` using env-driven `Settings`."""
    provider = settings.llm_provider.strip().lower()
    cache = EvalDiskCache(
        enabled=settings.eval_llm_cache,
        cache_dir=settings.eval_llm_cache_dir,
    )

    if provider == "self_hosted":
        return _build_self_hosted_client(settings, cache)

    model = model_override or settings.llm_model
    if not model:
        raise ValueError("LLM_MODEL (or JUDGE_MODEL) must be configured in .env")

    if provider == "cascade":
        primary = _build_self_hosted_client(settings, cache)
        fallback_settings = settings.model_copy(
            update={"llm_provider": settings.cascade_fallback_provider}
        )
        fallback = build_llm_client(fallback_settings, model_override=model_override)
        policy = CascadePolicy(
            min_citations_when_answered=settings.cascade_min_citations_when_answered,
            fallback_on_abstain=settings.cascade_fallback_on_abstain,
            max_primary_latency_ms=settings.cascade_max_primary_latency_ms,
        )
        return VerifierCascadeLLMClient(primary=primary, fallback=fallback, policy=policy)

    if provider == "gemini":
        api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
        return GeminiLLMClient(
            api_key=api_key,
            model=model,
            temperature=settings.llm_temperature,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
            cache=cache,
        )
    if provider == "vertex":
        project = (settings.vertex_project or settings.gcp_project_id or "").strip()
        location = (settings.vertex_location or settings.gcp_region or "us-central1").strip()
        return GeminiLLMClient(
            model=model,
            temperature=settings.llm_temperature,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
            cache=cache,
            vertexai=True,
            project=project,
            location=location,
        )
    if provider == "openai":
        api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
        return OpenAICompatLLMClient(
            base_url=str(settings.openai_base_url),
            model=model,
            api_key=api_key,
            temperature=settings.llm_temperature,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
            constrained_decoding=True,
            is_openai_api=True,
            reasoning_effort=settings.llm_reasoning_effort,
            cache=cache,
        )
    if provider == "anthropic":
        api_key = (
            settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else ""
        )
        return AnthropicLLMClient(
            api_key=api_key,
            model=model,
            base_url=str(settings.anthropic_base_url),
            temperature=settings.llm_temperature,
            reasoning_effort=settings.llm_reasoning_effort,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
            cache=cache,
        )
    if provider == "ollama":
        return OllamaLLMClient(
            base_url=str(settings.ollama_base_url),
            model=model,
            temperature=settings.llm_temperature,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
            cache=cache,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}")
