"""OpenAI-compatible async LLM client for vLLM / SGLang self-hosted endpoints (D1-D4)."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from gdelt_intel.llm.base import LLMUsage
from gdelt_intel.llm.cache import EvalDiskCache

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
IdTokenProvider = Callable[[str], Awaitable[str]]


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if len(lines) >= 2:
            txt = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:])
    return txt.strip()


class OpenAICompatLLMClient:
    """Async OpenAI-compatible client supporting vLLM/SGLang prefix-ordered & constrained JSON."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_sec: int = 30,
        max_retries: int = 3,
        constrained_decoding: bool = True,
        use_iam_id_token: bool = False,
        id_token_provider: IdTokenProvider | None = None,
        cache: EvalDiskCache | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._temperature = temperature
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries
        self._constrained_decoding = constrained_decoding
        self._use_iam_id_token = use_iam_id_token
        self._id_token_provider = id_token_provider
        self._cache = cache or EvalDiskCache(enabled=False)
        self._external_client = client
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self._model

    async def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key and self._api_key.strip():
            headers["Authorization"] = f"Bearer {self._api_key.strip()}"
        if self._use_iam_id_token and self._id_token_provider is not None:
            tok = await self._id_token_provider(self._base_url)
            if tok:
                headers["X-Serverless-Authorization"] = f"Bearer {tok}"
        return headers

    async def _post_chat_completions(self, payload: dict[str, Any]) -> tuple[str, LLMUsage]:
        endpoint = (
            self._base_url
            if self._base_url.endswith("/v1/chat/completions")
            else f"{self._base_url}/v1/chat/completions"
        )
        headers = await self._build_headers()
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
                choices = body.get("choices") or []
                if not choices:
                    raise ValueError("OpenAI-compatible response missing choices")
                content = str(choices[0].get("message", {}).get("content", ""))
                usage_raw = body.get("usage") or {}
                prompt_details = usage_raw.get("prompt_tokens_details") or {}
                cached_tok = int(prompt_details.get("cached_tokens") or 0)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                usage = LLMUsage(
                    model=str(body.get("model") or self._model),
                    input_tokens=int(usage_raw.get("prompt_tokens") or 0),
                    cached_input_tokens=cached_tok,
                    output_tokens=int(usage_raw.get("completion_tokens") or 0),
                    cached=False,
                    latency_ms=round(elapsed_ms, 3),
                )
                return content, usage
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
    def _build_messages(*, prompt: str, system_instruction: str | None) -> list[dict[str, str]]:
        # Stable prefix ordering: keep invariant system instruction first for KV prefix caching.
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate_text(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[str, LLMUsage]:
        """Generate plain-text completion via OpenAI `/v1/chat/completions`."""
        temp = self._temperature if temperature is None else temperature
        cache_key = self._cache.build_key(
            model=f"oai:{self._model}",
            temperature=temp,
            system_instruction=system_instruction,
            prompt=prompt,
            schema_signature="text",
            max_output_tokens=max_output_tokens,
        )
        cached = await self._cache.get(cache_key)
        if cached is not None:
            return cached

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._build_messages(prompt=prompt, system_instruction=system_instruction),
            "temperature": temp,
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max_output_tokens

        text, usage = await self._post_chat_completions(payload)
        await self._cache.set(cache_key, text=text, usage=usage)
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
        """Generate structured JSON constrained by `schema.model_json_schema()`."""
        temp = self._temperature if temperature is None else temperature
        json_schema = schema.model_json_schema()
        schema_sig = json.dumps(json_schema, sort_keys=True, separators=(",", ":"))
        cache_key = self._cache.build_key(
            model=f"oai:{self._model}",
            temperature=temp,
            system_instruction=system_instruction,
            prompt=prompt,
            schema_signature=schema_sig,
            max_output_tokens=max_output_tokens,
        )
        cached = await self._cache.get(cache_key)
        if cached is not None:
            cached_text, cached_usage = cached
            return schema.model_validate_json(_strip_json_fences(cached_text)), cached_usage

        sys_text = system_instruction or ""
        if not self._constrained_decoding:
            schema_hint = f"\nRespond strictly with valid JSON matching schema: {schema_sig}"
            sys_text = f"{sys_text}{schema_hint}".strip()

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._build_messages(prompt=prompt, system_instruction=sys_text or None),
            "temperature": temp,
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max_output_tokens
        if self._constrained_decoding:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": json_schema,
                },
            }

        raw_text, usage = await self._post_chat_completions(payload)
        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = schema.model_validate_json(cleaned)
        except ValidationError:
            parsed = schema.model_validate(json.loads(cleaned))
        await self._cache.set(cache_key, text=parsed.model_dump_json(), usage=usage)
        return parsed, usage
