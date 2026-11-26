"""OpenAI-compatible chat completion route for configured inference backends."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from microformer.api.contracts import BackendError
from microformer.api.schemas import ChatCompletionRequest
from microformer.api.serializers import chat_completion, chat_completion_chunk, normalize_finish_reason


router = APIRouter()


def _sampling_options(body: ChatCompletionRequest) -> dict[str, Any]:
    fields = (
        "max_tokens", "max_completion_tokens", "stop", "temperature", "top_p", "top_k",
        "min_p", "repetition_penalty", "no_repeat_ngram_size", "num_beams",
    )
    return {field: getattr(body, field) for field in fields if getattr(body, field) is not None}


@router.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request) -> Any:
    if body.model not in {None, request.app.state.model_id}:
        raise HTTPException(status_code=404, detail=f"Unknown model: {body.model}")
    if body.tools or body.tool_choice not in (None, "none"):
        raise HTTPException(status_code=400, detail="Tool calling is not enabled for this model.")
    if body.stream and not request.app.state.streaming_enabled:
        raise HTTPException(status_code=400, detail="This model does not support streaming output.")

    messages = [message.model_dump(exclude_none=True) for message in body.messages]
    try:
        prompt = await run_in_threadpool(request.app.state.processor.prepare_chat, messages)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sampling = _sampling_options(body)

    if body.stream:
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        model_id = request.app.state.model_id

        async def event_stream():
            role = chat_completion_chunk(request_id, created, model_id, delta={"role": "assistant"})
            yield f"data: {json.dumps(role, ensure_ascii=False)}\n\n"
            try:
                async for event in request.app.state.backend.stream(prompt, sampling):
                    if event.text:
                        chunk = chat_completion_chunk(
                            request_id, created, model_id, delta={"content": event.text}
                        )
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    if event.finish_reason is not None:
                        finish = chat_completion_chunk(
                            request_id,
                            created,
                            model_id,
                            delta={},
                            finish_reason=normalize_finish_reason(event.finish_reason),
                            usage={
                                "prompt_tokens": event.prompt_tokens or 0,
                                "completion_tokens": event.completion_tokens or 0,
                                "total_tokens": (event.prompt_tokens or 0) + (event.completion_tokens or 0),
                            },
                        )
                        yield f"data: {json.dumps(finish, ensure_ascii=False)}\n\n"
            except Exception as exc:
                message = str(exc) if isinstance(exc, (ValueError, BackendError)) else "Inference request failed."
                error = {"error": {"message": message, "type": "server_error"}}
                yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    try:
        result = await run_in_threadpool(request.app.state.backend.generate, prompt, sampling)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except BackendError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return chat_completion(result, request.app.state.model_id)
