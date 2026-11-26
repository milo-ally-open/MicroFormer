"""Serialize backend results to OpenAI-compatible response objects."""

from __future__ import annotations

import time
import uuid
from typing import Any


def normalize_finish_reason(reason: str | None) -> str:
    return "length" if reason and "length" in reason.lower() else "stop"


def chat_completion(result: Any, model_id: str) -> dict[str, Any]:
    prompt_tokens = int(result.prompt_tokens or 0)
    completion_tokens = int(result.completion_tokens or 0)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result.text},
            "finish_reason": normalize_finish_reason(result.finish_reason),
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def chat_completion_chunk(
    request_id: str,
    created: int,
    model_id: str,
    *,
    delta: dict[str, Any],
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": request_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if usage is not None:
        result["usage"] = usage
    return result
