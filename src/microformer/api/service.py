"""Compose configured model processors, named backends, and plugin runtimes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from microformer.api.app import create_app
from microformer.backends.tensorrt_llm import TensorRTLLMBackend

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _factory(path: str) -> Any:
    module_name, separator, attribute = path.partition(":")
    if not separator:
        raise ValueError("Factory paths must use module:attribute syntax.")
    return getattr(importlib.import_module(module_name), attribute)


def _resolve_path(value: str, *, base: Path = PROJECT_ROOT) -> Path:
    target = Path(value).expanduser()
    if not target.is_absolute():
        target = base / target
    return target.resolve()


def _resolve_injected(value: Any, context: Mapping[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith("$"):
        parts = value[1:].split(".")
        key = parts[0]
        if key not in context:
            raise ValueError(f"Unknown runtime factory injection: {value!r}.")
        resolved = context[key]
        for part in parts[1:]:
            if not isinstance(resolved, Mapping) or part not in resolved:
                raise ValueError(f"Unknown runtime factory injection: {value!r}.")
            resolved = resolved[part]
        return resolved
    if isinstance(value, dict):
        return {key: _resolve_injected(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_injected(item, context) for item in value]
    return value


def _create_backend(
    name: str,
    config: Mapping[str, Any],
    *,
    model_path: Path,
    model_config: Mapping[str, Any],
    sampling_defaults: Mapping[str, Any],
) -> Any:
    backend_name = config.get("name")
    if backend_name == "tensorrt_llm":
        options = config.get("options", {})
        environment = config.get("environment", {})
        if not isinstance(options, dict):
            raise ValueError(f"backends.{name}.options must be a mapping.")
        if not isinstance(environment, dict):
            raise ValueError(f"backends.{name}.environment must be a mapping.")
        model_module = str(config.get("model_module", "")).strip()
        if model_config.get("trtllm_support") not in {"native", "custom"} or not model_module:
            raise RuntimeError(f"{name} has no ready local TensorRT-LLM model provider.")
        selected_model_path = config.get("model_path")
        return TensorRTLLMBackend(
            model_path=_resolve_path(str(selected_model_path)) if selected_model_path else model_path,
            runtime_options=options,
            runtime_environment=environment,
            sampling_defaults={**sampling_defaults, **config.get("generation", {})},
            model_module=model_module,
        )

    if backend_name == "tensorrt":
        from microformer.backends.tensorrt import TensorRTBackend

        programs = config.get("programs", {})
        if not isinstance(programs, dict) or not programs:
            raise ValueError(f"backends.{name}.programs must map names to AOT artifact filenames.")
        artifact_dir_value = str(config.get("artifact_dir", "")).strip()
        if not artifact_dir_value:
            raise ValueError(f"backends.{name}.artifact_dir is required for the TensorRT backend.")
        return TensorRTBackend(
            artifact_dir=_resolve_path(artifact_dir_value),
            programs={str(key): str(value) for key, value in programs.items()},
            device=str(config.get("device", "cuda:0")),
        )

    raise ValueError(
        f"Unsupported backend name {backend_name!r} in backends.{name}; "
        "supported backends are 'tensorrt_llm' and 'tensorrt'."
    )


def create_app_from_manifest(manifest_path: str | Path):
    path = Path(manifest_path).resolve()
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Model manifest must contain a mapping: {path}")
    model = manifest.get("model")
    generation = manifest.get("generation", {})
    api_config = manifest.get("api", {})
    if not all(isinstance(item, dict) for item in (model, generation, api_config)):
        raise ValueError("model.yml requires model, generation, and api mappings.")
    model_value = str(model.get("path", "")).strip()
    if not model_value:
        raise ValueError("model.path must point to a local checkpoint.")
    model_path = _resolve_path(model_value)
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Local model config.json was not found: {model_path}")

    backend_specs = manifest.get("backends")
    if backend_specs is None:
        legacy_config = manifest.get("backend")
        if not isinstance(legacy_config, dict):
            raise ValueError("model.yml requires either backend or backends mapping.")
        backend_specs = {str(manifest.get("primary_backend", "default")): legacy_config}
    if not isinstance(backend_specs, dict) or not backend_specs:
        raise ValueError("backends must map unique backend names to backend configuration mappings.")

    backends: dict[str, Any] = {}
    for name, config in backend_specs.items():
        if not isinstance(config, dict):
            raise ValueError(f"backends.{name} must be a mapping.")
        backends[str(name)] = _create_backend(
            str(name),
            config,
            model_path=model_path,
            model_config=model,
            sampling_defaults=generation,
        )
    primary_name = str(manifest.get("primary_backend") or next(iter(backends)))
    if primary_name not in backends:
        raise ValueError(f"primary_backend {primary_name!r} is not defined in backends.")
    primary_backend = backends[primary_name]

    processor_factory_path = str(manifest.get("processor_factory", "")).strip()
    if not processor_factory_path:
        raise ValueError("processor_factory must point to a local model processor factory.")
    processor_factory = _factory(processor_factory_path)
    processor_options = manifest.get("processor_options", {})
    if not processor_options:
        processor_options = backend_specs.get(primary_name, {}).get("processor_options", {})
    if not isinstance(processor_options, dict):
        raise ValueError("processor_options must be a mapping.")
    processor = processor_factory(model_path, **processor_options)

    runtime = None
    runtime_factory_path = str(manifest.get("runtime_factory", "")).strip()
    runtime_options = manifest.get("runtime_options", manifest.get("runtime", {}))
    runtime_factory_args = manifest.get("runtime_factory_args", {})
    if not isinstance(runtime_options, dict) or not isinstance(runtime_factory_args, dict):
        raise ValueError("runtime_options and runtime_factory_args must be mappings.")
    if runtime_factory_path:
        runtime_context = {
            "backends": backends,
            "backend": primary_backend,
            "processor": processor,
            "model_path": model_path,
            "runtime_options": runtime_options,
        }
        arguments = _resolve_injected(runtime_factory_args, runtime_context)
        runtime = _factory(runtime_factory_path)(**arguments)

    routers: list[Any] = []
    router_paths = api_config.get("routers", [])
    if not isinstance(router_paths, list):
        raise ValueError("api.routers must be a list of module:attribute paths.")
    for router_path in router_paths:
        routers.append(_factory(str(router_path)))

    return create_app(
        backend=primary_backend,
        backends=backends,
        processor=processor,
        model_id=str(api_config.get("model_id") or manifest.get("alias")),
        revision=str(model.get("revision", "unknown")),
        quantization=str(model.get("quantization", "none")),
        max_request_bytes=int(api_config.get("max_request_bytes", 16 * 1024 * 1024)),
        streaming_enabled=bool(api_config.get("streaming", True)),
        title=f"{manifest.get('display_name', manifest.get('alias'))} API",
        additional_routers=routers,
        runtime=runtime,
        include_chat_completions=bool(api_config.get("include_chat_completions", True)),
        max_video_frames=int(api_config.get("max_video_frames", 50)),
    )
