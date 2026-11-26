"""FastAPI surface over a single inference backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from microformer.api import chat_completions
from microformer.api.errors import InferenceError
from microformer.api.schemas import HealthResponse, ModelListResponse


class RequestBodyLimitMiddleware:
    def __init__(self, app: Any, limit_bytes: int) -> None:
        self.app = app
        self.limit_bytes = limit_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        values = [value for key, value in scope.get("headers", ()) if key.lower() == b"content-length"]
        if len(values) > 1 or (values and not values[0].isdigit()):
            response = JSONResponse(status_code=400, content={"detail": "A valid Content-Length is required."})
            await response(scope, receive, send)
            return
        if values and int(values[0]) > self.limit_bytes:
            response = JSONResponse(
                status_code=413,
                content={"detail": f"Request exceeds the configured {self.limit_bytes}-byte limit."},
            )
            await response(scope, receive, send)
            return
        if values:
            await self.app(scope, receive, send)
            return

        # Some valid HTTP clients use chunked transfer encoding and omit
        # Content-Length. Buffer at most the configured limit and replay the
        # accepted body to FastAPI so the size limit still applies.
        buffered_messages: list[dict[str, Any]] = []
        body_bytes = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body_bytes += len(message.get("body", b""))
            if body_bytes > self.limit_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": f"Request exceeds the configured {self.limit_bytes}-byte limit."},
                )
                await response(scope, receive, send)
                return
            buffered_messages.append(message)
            if not message.get("more_body", False):
                break

        replay_index = 0

        async def replay_receive() -> dict[str, Any]:
            nonlocal replay_index
            if replay_index < len(buffered_messages):
                message = buffered_messages[replay_index]
                replay_index += 1
                return message
            return await receive()

        await self.app(scope, replay_receive, send)


def create_app(
    *,
    backend: Any,
    processor: Any,
    model_id: str,
    revision: str,
    quantization: str = "none",
    max_request_bytes: int = 16 * 1024 * 1024,
    streaming_enabled: bool = True,
    title: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            processor.start()
            backend.start()
            yield
        finally:
            try:
                backend.close()
            finally:
                processor.close()

    app = FastAPI(title=title or f"{model_id} API", version="0.1.0", lifespan=lifespan)
    app.state.backend = backend
    app.state.processor = processor
    app.state.model_id = model_id
    app.state.revision = revision
    app.state.quantization = quantization
    app.state.streaming_enabled = streaming_enabled
    app.add_middleware(RequestBodyLimitMiddleware, limit_bytes=max_request_bytes)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> dict[str, Any]:
        return {
            "status": "ok" if request.app.state.backend.is_started else "starting",
            "backend": getattr(request.app.state.backend, "backend_name", "tensorrt_llm"),
            "model": request.app.state.model_id,
            "revision": request.app.state.revision,
            "quantization": request.app.state.quantization,
            "live_sessions": 0,
        }

    @app.get("/v1/models", response_model=ModelListResponse)
    def models(request: Request) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": request.app.state.model_id, "object": "model", "created": 0, "owned_by": "local"}],
        }

    @app.exception_handler(InferenceError)
    async def inference_error_handler(_: Request, exc: InferenceError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    app.include_router(chat_completions.router)
    return app
