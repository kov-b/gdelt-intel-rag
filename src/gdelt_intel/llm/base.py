"""Core LLM protocol and token-usage models shared across providers and evaluators."""

from __future__ import annotations

from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


class LLMUsage(BaseModel):
    """Per-call model usage captured for cost accounting and latency telemetry."""

    model: str
    input_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    stop_reason: str = ""
    cached: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


class StructuredOutputError(ValueError):
    """Raised when a model fails structured output parsing, truncates, or refuses."""

    def __init__(
        self,
        message: str,
        *,
        usage: LLMUsage | None = None,
        stop_reason: str = "",
        kind: Literal["schema_error", "max_tokens", "refusal"] = "schema_error",
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.stop_reason = stop_reason
        self.kind = kind


class LLMClient(Protocol):
    """Provider-agnostic async interface enabling Gemini, Ollama, and FakeLLM swaps."""

    @property
    def model_name(self) -> str: ...

    async def generate_text(
        self,
        *,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[str, LLMUsage]: ...

    async def generate_structured(
        self,
        *,
        prompt: str,
        schema: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> tuple[T, LLMUsage]: ...
