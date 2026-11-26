"""Internal API contracts shared with the configured inference backend."""

from __future__ import annotations

from dataclasses import dataclass


class BackendError(RuntimeError):
    """The configured inference backend could not start or complete a request."""


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    token_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class GenerationChunk:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
