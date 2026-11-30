"""FastAPI surface over a processor, named inference backends, and a runtime."""

from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import Mapping
from typing import Any, Sequence

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware as StarletteCORSMiddleware

from microformer.api import chat_completions
from microformer.api.errors import InferenceError
from microformer.api.schemas import HealthResponse, ModelListResponse


class LocalDemoCORSMiddleware(StarletteCORSMiddleware):
    def __init__(self, app: Any) -> None:
        super().__init__(
            app,
            allow_origin_regex=r"^(null|https?://(localhost|127\.0\.0\.1)(:\d+)?)$",
            allow_methods=["*"],
            allow_headers=["*"],
        )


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
    additional_routers: Sequence[APIRouter] = (),
    runtime: Any | None = None,
    backends: Mapping[str, Any] | None = None,
    include_chat_completions: bool = True,
    max_video_frames: int = 50,
) -> FastAPI:
    backend_map = dict(backends or {"default": backend})
    if not backend_map:
        raise ValueError("At least one inference backend must be configured.")
    if backend not in backend_map.values():
        backend_map.setdefault("default", backend)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started_backends: list[Any] = []
        try:
            processor.start()
            seen: set[int] = set()
            for configured_backend in backend_map.values():
                if id(configured_backend) in seen:
                    continue
                seen.add(id(configured_backend))
                configured_backend.start()
                started_backends.append(configured_backend)
            start_runtime = getattr(runtime, "start", None)
            if callable(start_runtime):
                start_runtime()
            yield
        finally:
            video_sessions = getattr(app.state, "sam3_video_sessions", None)
            if video_sessions is not None:
                video_sessions.sessions.clear()
            app.state.live_sessions = 0
            close_runtime = getattr(runtime, "close", None)
            try:
                if callable(close_runtime):
                    close_runtime()
            finally:
                try:
                    for configured_backend in reversed(started_backends):
                        configured_backend.close()
                finally:
                    processor.close()

    app = FastAPI(title=title or f"{model_id} API", version="0.1.0", lifespan=lifespan)
    app.state.backend = backend
    app.state.backends = backend_map
    app.state.processor = processor
    app.state.model_id = model_id
    app.state.revision = revision
    app.state.quantization = quantization
    app.state.streaming_enabled = streaming_enabled
    app.state.runtime = runtime
    app.state.max_request_bytes = max_request_bytes
    app.state.max_video_frames = max_video_frames
    app.add_middleware(LocalDemoCORSMiddleware)
    # Keep disabled for upload APIs to avoid buffering entire multipart bodies.
    # app.add_middleware(RequestBodyLimitMiddleware, limit_bytes=max_request_bytes)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> dict[str, Any]:
        backend_status = {
            name: "ready" if getattr(configured_backend, "is_started", False) else "starting"
            for name, configured_backend in request.app.state.backends.items()
        }
        return {
            "status": "ok" if all(value == "ready" for value in backend_status.values()) else "starting",
            "backend": getattr(request.app.state.backend, "backend_name", "tensorrt_llm"),
            "backends": backend_status,
            "model": request.app.state.model_id,
            "revision": request.app.state.revision,
            "quantization": request.app.state.quantization,
            "live_sessions": int(getattr(request.app.state, "live_sessions", 0)),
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

    if include_chat_completions:
        app.include_router(chat_completions.router)
    for router in additional_routers:
        app.include_router(router)
    return app
