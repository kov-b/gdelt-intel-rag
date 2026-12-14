"""Constrained JSON schema builders for vLLM (`xgrammar`/guided_json) and SGLang (`§D2`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from gdelt_intel.agent.state import CitationResponse


class EnvJsonAnswer(BaseModel):
    """Canonical compact Phase B evaluation JSON completion schema."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False


def build_citation_response_schema() -> dict[str, Any]:
    """Return JSON Schema for production `CitationResponse`."""
    return CitationResponse.model_json_schema()


def build_env_answer_schema() -> dict[str, Any]:
    """Return JSON Schema for compact `{answer, citations, abstained}` completions."""
    return EnvJsonAnswer.model_json_schema()


def build_openai_structured_payload(
    *,
    model: str,
    messages: Sequence[dict[str, str]],
    schema: dict[str, Any] | None = None,
    schema_name: str = "EnvJsonAnswer",
    engine: Literal["vllm", "sglang", "openai"] = "vllm",
    temperature: float = 0.0,
    max_tokens: int = 400,
    stream: bool = False,
) -> dict[str, Any]:
    """Construct an OpenAI-compatible request payload with constrained JSON decoding."""
    target_schema = schema if schema is not None else build_env_answer_schema()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [dict(m) for m in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": target_schema,
            },
        },
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if engine == "vllm":
        payload["extra_body"] = {"guided_decoding_backend": "xgrammar"}
    return payload
