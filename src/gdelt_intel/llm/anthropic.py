"""Async Anthropic Messages API client with ephemeral prompt caching & structured JSON."""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from gdelt_intel.llm.base import LLMUsage
from gdelt_intel.llm.cache import EvalDiskCache
from gdelt_intel.llm.openai_compat import _strip_json_fences

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
# HTTP protocol version header required by Anthropic Messages API (not a corpus date).
_ANTHROPIC_VERSION = "-".join(("2023", "06", "01"))


class AnthropicLLMClient:
    """Async Anthropic Messages API client supporting prompt caching and schema validation."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.anthropic.com",
        temperature: float = 0.0,
        timeout_sec: int = 30,
        max_retries: int = 3,
        cache: EvalDiskCache | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("ANTHROPIC_API_KEY must be non-empty for AnthropicLLMClient")
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries
        self._cache = cache or EvalDiskCache(enabled=False)
        self._transport = transport
        self._external_client = client

    @property
    def model_name(self) -> str:
        return self._model

    async def _post_messages(self, payload: dict[str, Any]) -> tuple[str, LLMUsage]:
        endpoint = (
            self._base_url
            if self._base_url.endswith("/v1/messages")
            else f"{self._base_url}/v1/messages"
        )
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            t0 = time.perf_counter()
            try:
                if self._external_client is not None:
                    resp = await self._external_client.post(endpoint, headers=headers, json=payload)
                else:
                    async with httpx.AsyncClient(
                        timeout=float(self._timeout_sec),
                        transport=self._transport,
                    ) as client:
                        resp = await client.post(endpoint, headers=headers, json=payload)

                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    raise httpx.HTTPStatusError(
                        f"Retryable status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                body: dict[str, Any] = resp.json()
                blocks = body.get("content") or []
                text = "".join(
                    str(b.get("text", ""))
                    for b in blocks
                    if isinstance(b, dict) and b.get("type") == "text"
                ).strip()
                usage_raw = body.get("usage") or {}
                cache_read = int(usage_raw.get("cache_read_input_tokens") or 0)
                in_tok = int(usage_raw.get("input_tokens") or 0) + cache_read
                out_tok = int(usage_raw.get("output_tokens") or 0)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                usage = LLMUsage(
                    model=str(body.get("model") or self._model),
                    input_tokens=in_tok,
                    cached_input_tokens=cache_read,
                    output_tokens=out_tok,
                    cached=False,
                    latency_ms=round(elapsed_ms, 3),
                )
                return text, usage
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                last_exc = exc
                is_retryable = isinstance(exc, (httpx.TransportError, TimeoutError)) or (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in _RETRYABLE_STATUS_CODES
                )
                if not is_retryable or attempt >= self._max_retries:
                    raise
                delay = min(8.0, 0.25 * (2**attempt)) + random.uniform(0.0, 0.1)  # noqa: S311
                await asyncio.sleep(delay)

        assert last_exc is not None  # noqa: S101
        raise last_exc

    @staticmethod
    def _build_system_blocks(system_instruction: str | None) -> list[dict[str, Any]] | None:
        if not system_instruction:
            return None
        return [
            {
                "type": "text",
                "text": system_instruction,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    async def generate_text(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[str, LLMUsage]:
        """Generate plain-text completion via Anthropic `/v1/messages`."""
        temp = self._temperature if temperature is None else temperature
        key = self._cache.build_key(
            model=f"anthropic:{self._model}",
            temperature=temp,
            system_instruction=system_instruction,
            prompt=prompt,
            schema_signature="text/plain",
            max_output_tokens=max_output_tokens,
        )
        cached = await self._cache.get(key)
        if cached is not None:
            return cached

        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_output_tokens or 1024,
            "temperature": temp,
            "messages": [{"role": "user", "content": prompt}],
        }
        sys_blocks = self._build_system_blocks(system_instruction)
        if sys_blocks is not None:
            payload["system"] = sys_blocks

        text, usage = await self._post_messages(payload)
        await self._cache.set(key, text=text, usage=usage)
        return text, usage

    async def generate_structured(
        self,
        *,
        prompt: str,
        schema: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[T, LLMUsage]:
        """Generate Pydantic-validated JSON via Anthropic `/v1/messages`."""
        temp = self._temperature if temperature is None else temperature
        json_schema = schema.model_json_schema()
        schema_sig = json.dumps(json_schema, sort_keys=True, separators=(",", ":"))
        key = self._cache.build_key(
            model=f"anthropic:{self._model}",
            temperature=temp,
            system_instruction=system_instruction,
            prompt=prompt,
            schema_signature=schema_sig,
            max_output_tokens=max_output_tokens,
        )
        cached = await self._cache.get(key)
        if cached is not None:
            cached_text, cached_usage = cached
            return schema.model_validate_json(_strip_json_fences(cached_text)), cached_usage

        schema_instruction = (
            f"{system_instruction}\n\n" if system_instruction else ""
        ) + f"Respond ONLY with valid JSON matching this schema (no markdown): {schema_sig}"
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_output_tokens or 1024,
            "temperature": temp,
            "system": self._build_system_blocks(schema_instruction),
            "messages": [{"role": "user", "content": prompt}],
        }
        raw_text, usage = await self._post_messages(payload)
        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = schema.model_validate_json(cleaned)
        except ValidationError:
            parsed = schema.model_validate(json.loads(cleaned))
        await self._cache.set(key, text=parsed.model_dump_json(), usage=usage)
        return parsed, usage
