"""Compose the configured model processor, inference backend, and API."""

from __future__ import annotations

import importlib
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


def create_app_from_manifest(manifest_path: str | Path):
    path = Path(manifest_path).resolve()
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Model manifest must contain a mapping: {path}")
    model = manifest.get("model")
    backend_config = manifest.get("backend")
    generation = manifest.get("generation", {})
    api_config = manifest.get("api", {})
    if not all(isinstance(item, dict) for item in (model, backend_config, generation, api_config)):
        raise ValueError("model.yml requires model, backend, generation, and api mappings.")
    model_value = str(model.get("path", "")).strip()
    if not model_value:
        raise ValueError("model.path must point to a local checkpoint.")
    model_path = Path(model_value).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model_path = model_path.resolve()
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Local model config.json was not found: {model_path}")

    backend_name = backend_config.get("name")
    if backend_name == "tensorrt":
        if api_config.get("kind") != "sam3":
            raise ValueError(
                "The TensorRT AOT backend is available, but this manifest does not declare api.kind: sam3."
            )
        from microformer.api.annotation import router as annotation_router
        from microformer.backends.tensorrt import TensorRTBackend
        from microformer.models.sam3.modeling_sam3 import Sam3TensorRTRuntime

        programs = backend_config.get("programs", {})
        if not isinstance(programs, dict) or not programs:
            raise ValueError("backend.programs must map model module names to AOT artifact filenames.")
        artifact_value = str(backend_config.get("artifact_dir", "")).strip()
        if not artifact_value:
            raise ValueError("backend.artifact_dir is required for the TensorRT backend.")
        artifact_dir = Path(artifact_value).expanduser()
        if not artifact_dir.is_absolute():
            artifact_dir = PROJECT_ROOT / artifact_dir
        processor_factory = _factory(str(manifest.get("processor_factory", "")))
        processor_options = manifest.get("processor_options", {})
        runtime_config = manifest.get("runtime", {})
        if not isinstance(runtime_config, dict):
            raise ValueError("runtime must be a mapping.")
        processor = processor_factory(model_path, **processor_options)
        backend = TensorRTBackend(
            artifact_dir=artifact_dir,
            programs={str(name): str(filename) for name, filename in programs.items()},
        )
        runtime = Sam3TensorRTRuntime(
            backend,
            processor,
            score_threshold=float(runtime_config.get("score_threshold", 0.5)),
            mask_threshold=float(runtime_config.get("mask_threshold", 0.5)),
            semantic_threshold=float(runtime_config.get("semantic_threshold", 0.5)),
            tracker_mask_threshold=float(runtime_config.get("tracker_mask_threshold", 0.0)),
        )
        return create_app(
            backend=backend,
            processor=processor,
            model_id=str(api_config.get("model_id") or manifest.get("alias")),
            revision=str(model.get("revision", "unknown")),
            quantization=str(model.get("quantization", "none")),
            max_request_bytes=int(api_config.get("max_request_bytes", 512 * 1024 * 1024)),
            streaming_enabled=False,
            title=f"{manifest.get('display_name', manifest.get('alias'))} API",
            additional_routers=(annotation_router,),
            runtime=runtime,
            include_chat_completions=False,
            max_video_frames=int(runtime_config.get("max_video_frames", 50)),
        )

    if backend_name != "tensorrt_llm":
        raise ValueError(
            f"Unsupported backend.name: {backend_name!r}; supported backends are 'tensorrt_llm' and 'tensorrt'."
        )

    options = backend_config.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("backend.options must be a mapping.")

    model_module = str(backend_config.get("model_module", "")).strip()
    if model.get("trtllm_support") not in {"native", "custom"} or not model_module:
        raise RuntimeError(
            f"{manifest.get('alias')} has no ready local TensorRT-LLM model provider."
        )
    processor_factory = _factory(str(manifest.get("processor_factory", "")))
    processor = processor_factory(model_path, **backend_config.get("processor_options", {}))
    backend = TensorRTLLMBackend(
        model_path=model_path,
        runtime_options=options,
        runtime_environment=backend_config.get("environment", {}),
        sampling_defaults=generation,
        model_module=model_module,
    )
    return create_app(
        backend=backend,
        processor=processor,
        model_id=str(api_config.get("model_id") or manifest.get("alias")),
        revision=str(model.get("revision", "unknown")),
        quantization=str(model.get("quantization", "none")),
        max_request_bytes=int(api_config.get("max_request_bytes", 16 * 1024 * 1024)),
        streaming_enabled=bool(api_config.get("streaming", True)),
        title=f"{manifest.get('display_name', manifest.get('alias'))} API",
    )
