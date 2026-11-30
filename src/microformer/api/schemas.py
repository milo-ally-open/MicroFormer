"""Minimal OpenAI-compatible schemas for MicroFormer API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class APIModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class ImageURL(APIModel):
    url: str
    detail: str | None = None


class TextContentPart(APIModel):
    type: Literal["text"]
    text: str


class ImageContentPart(APIModel):
    type: Literal["image_url"]
    image_url: ImageURL


class ChatMessage(APIModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[TextContentPart | ImageContentPart] | None = None


class GenerationRequest(APIModel):
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stop: str | list[str] | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0, le=1)
    repetition_penalty: float | None = Field(default=None, gt=0)
    no_repeat_ngram_size: int | None = Field(default=None, ge=0)
    num_beams: int | None = Field(default=None, ge=1)


class ChatCompletionRequest(GenerationRequest):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None


class TokenUsage(APIModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class AssistantMessage(APIModel):
    role: Literal["assistant"] = "assistant"
    content: str | None


class CompletionChoice(APIModel):
    index: int = 0
    message: AssistantMessage
    finish_reason: Literal["stop", "length"]


class ChatCompletionResponse(APIModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: TokenUsage


class StreamDelta(APIModel):
    role: Literal["assistant"] | None = None
    content: str | None = None


class StreamChoice(APIModel):
    index: int = 0
    delta: StreamDelta
    finish_reason: Literal["stop", "length"] | None = None


class ChatCompletionChunk(APIModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]
    usage: TokenUsage | None = None


class HealthResponse(APIModel):
    status: Literal["ok", "starting"]
    backend: str
    backends: dict[str, str] = Field(default_factory=dict)
    model: str
    revision: str
    quantization: str = "none"
    live_sessions: int = 0


class ModelCard(APIModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "local"


class ModelListResponse(APIModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]
