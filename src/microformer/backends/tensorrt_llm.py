"""Thin lifecycle and request adapter for TensorRT-LLM's Python LLM API.

This module deliberately imports TensorRT-LLM only when ``start`` is called,
so API configuration checks can run without initializing the TensorRT-LLM
runtime. Serving still requires the configured local model provider and TRT-LLM.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from microformer.api.contracts import BackendError, GenerationChunk, GenerationResult


class TensorRTLLMBackendError(BackendError):
    """Raised when the TensorRT-LLM backend is unavailable or misused."""


class TensorRTLLMBackend:
    """Create one TensorRT-LLM ``LLM`` per service and reuse it for requests."""

    backend_name = "tensorrt_llm"

    _SAMPLING_FIELDS = frozenset(
        {
            "max_tokens",
            "max_completion_tokens",
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "no_repeat_ngram_size",
            "include_stop_str_in_output",
            "stop",
            "seed",
            "num_beams",
            "skip_special_tokens",
            "detokenize",
        }
    )

    def __init__(
        self,
        model_path: str | Path,
        *,
        runtime_options: Mapping[str, Any] | None = None,
        runtime_environment: Mapping[str, str] | None = None,
        sampling_defaults: Mapping[str, Any] | None = None,
        model_module: str | None = None,
    ) -> None:
        model_value = str(model_path).strip()
        if not model_value:
            raise ValueError("A TensorRT-LLM model path or model identifier is required.")
        self.model_path = model_value
        self.runtime_options = dict(runtime_options or {})
        if "model" in self.runtime_options:
            raise ValueError("runtime_options must not override the model path.")
        if runtime_environment is not None and not isinstance(runtime_environment, Mapping):
            raise ValueError("runtime_environment must be a mapping of environment names to strings.")
        self.runtime_environment = dict(runtime_environment or {})
        if any(not isinstance(name, str) or not isinstance(value, str)
               for name, value in self.runtime_environment.items()):
            raise ValueError("runtime_environment must contain only string names and values.")
        self.sampling_defaults = dict(sampling_defaults or {})
        self.model_module = model_module.strip() if model_module else None
        if not self.model_module:
            raise ValueError("A local model provider module is required for TensorRT-LLM loading.")
        self._llm: Any | None = None
        self._sampling_params_type: type[Any] | None = None

    @property
    def is_started(self) -> bool:
        return self._llm is not None

    def start(self) -> None:
        """Import the configured model package entry, then construct the runtime once."""
        if self._llm is not None:
            return
        previous_environment = {
            name: os.environ.get(name) for name in self.runtime_environment
        }
        os.environ.update(self.runtime_environment)
        try:
            if self.model_module:
                importlib.import_module(self.model_module)
            try:
                from tensorrt_llm import LLM, SamplingParams
            except ImportError as exc:
                raise TensorRTLLMBackendError(
                    "TensorRT-LLM is required for models configured with this backend."
                ) from exc

            self._llm = LLM(model=self.model_path, **self.runtime_options)
            self._sampling_params_type = SamplingParams
        finally:
            for name, value in previous_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def close(self) -> None:
        """Shut down the runtime when the installed API exposes that method."""
        llm, self._llm = self._llm, None
        self._sampling_params_type = None
        if llm is None:
            return
        shutdown = getattr(llm, "shutdown", None)
        if callable(shutdown):
            shutdown()

    def _require_started(self) -> tuple[Any, type[Any]]:
        if self._llm is None or self._sampling_params_type is None:
            raise TensorRTLLMBackendError("TensorRT-LLM backend has not been started.")
        return self._llm, self._sampling_params_type

    def _sampling_params(self, request_options: Mapping[str, Any] | None) -> Any:
        _, sampling_params_type = self._require_started()
        request_values = {
            key: value for key, value in (request_options or {}).items() if value is not None
        }
        options = dict(self.sampling_defaults)
        options.update(request_values)

        unknown = set(options) - self._SAMPLING_FIELDS
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unsupported TensorRT-LLM sampling option(s): {names}.")

        token_limits = ("max_completion_tokens", "max_tokens", "max_new_tokens")
        request_limit = next((request_values[key] for key in token_limits if key in request_values), None)
        default_limit = next((self.sampling_defaults[key] for key in token_limits if key in self.sampling_defaults), None)
        max_tokens = request_limit if request_limit is not None else default_limit
        for key in token_limits:
            options.pop(key, None)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")

        num_beams = options.pop("num_beams", 1)
        if isinstance(num_beams, bool) or not isinstance(num_beams, int) or num_beams < 1:
            raise ValueError("num_beams must be a positive integer.")
        params: dict[str, Any] = {key: value for key, value in options.items() if value is not None}
        params["max_tokens"] = max_tokens
        if num_beams > 1:
            params["use_beam_search"] = True
            params["best_of"] = num_beams
        return sampling_params_type(**params)

    def generate(
        self,
        inputs: Any,
        request_options: Mapping[str, Any] | None = None,
    ) -> GenerationResult:
        """Run a non-streaming request; call from a worker thread in ASGI code."""
        llm, _ = self._require_started()
        output = llm.generate(
            inputs,
            sampling_params=self._sampling_params(request_options),
            use_tqdm=False,
        )
        return self._normalize_output(output, include_token_ids=True)

    @contextmanager
    def profile(self, output_dir: Path) -> Iterator[None]:
        """Capture a profiling window in the TensorRT-LLM executor."""
        llm, _ = self._require_started()
        start_profile = getattr(llm, "start_profile", None)
        stop_profile = getattr(llm, "stop_profile", None)
        if not callable(start_profile) or not callable(stop_profile):
            raise TensorRTLLMBackendError("The installed TensorRT-LLM does not expose runtime profiling.")
        start_profile(output_dir=str(output_dir))
        try:
            yield
        finally:
            stop_profile()

    async def stream(
        self,
        inputs: Any,
        request_options: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[GenerationChunk]:
        """Yield only new text from TensorRT-LLM's cumulative stream snapshots."""
        llm, _ = self._require_started()
        stream = llm.generate_async(
            inputs,
            sampling_params=self._sampling_params(request_options),
            streaming=True,
        )
        previous_text = ""
        try:
            async for output in stream:
                result = self._normalize_output(output)
                if not result.text.startswith(previous_text):
                    raise TensorRTLLMBackendError(
                        "TensorRT-LLM changed an already streamed output prefix."
                    )
                delta = result.text[len(previous_text) :]
                previous_text = result.text
                if delta or result.finish_reason is not None:
                    yield GenerationChunk(
                        text=delta,
                        finish_reason=result.finish_reason,
                        prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                    )
        finally:
            close_stream = getattr(stream, "aclose", None)
            if callable(close_stream):
                await close_stream()

    @classmethod
    def _normalize_output(cls, output: Any, *, include_token_ids: bool = False) -> GenerationResult:
        completion = cls._first_completion(output)
        text = getattr(completion, "text", None)
        if not isinstance(text, str):
            raise TensorRTLLMBackendError("TensorRT-LLM returned an output without text.")
        prompt_tokens = cls._count_tokens(getattr(output, "prompt_token_ids", None))
        token_ids = getattr(completion, "token_ids", None)
        completion_tokens = cls._count_tokens(token_ids)
        finish_reason = getattr(completion, "finish_reason", None)
        if finish_reason is not None:
            finish_reason = str(finish_reason)
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=finish_reason,
            token_ids=tuple(token_ids) if include_token_ids and completion_tokens is not None else None,
        )

    @staticmethod
    def _first_completion(output: Any) -> Any:
        completions = getattr(output, "outputs", None)
        if isinstance(completions, Sequence) and not isinstance(completions, (str, bytes)):
            if completions:
                return completions[0]
        if isinstance(getattr(output, "text", None), str):
            return output
        raise TensorRTLLMBackendError("TensorRT-LLM returned no completion output.")

    @staticmethod
    def _count_tokens(token_ids: Any) -> int | None:
        if token_ids is None:
            return None
        try:
            return len(token_ids)
        except TypeError:
            return None
