#!/usr/bin/env python3
"""MicroFormer CLI for model discovery, static validation, and API serving."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = Path(__file__).resolve().parent / "models"


def _read_manifest(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"model.yml must contain a mapping: {path}")
    for name in ("alias", "display_name", "model", "generation", "api", "processor_factory"):
        if name not in value:
            raise ValueError(f"model.yml is missing {name!r}: {path}")
    if not isinstance(value["model"], dict):
        raise ValueError(f"model entry must be a mapping: {path}")
    if "backend" not in value and "backends" not in value:
        raise ValueError(f"model.yml requires backend or backends: {path}")
    backend_specs = _backend_specs(value)
    if not backend_specs or any(not isinstance(config, dict) for config in backend_specs.values()):
        raise ValueError(f"backend entries must be non-empty mappings: {path}")
    return value


def _backend_specs(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    specs = manifest.get("backends")
    if specs is not None:
        if not isinstance(specs, dict):
            raise ValueError("backends must be a mapping of names to backend configurations.")
        return specs
    backend = manifest.get("backend")
    if not isinstance(backend, dict):
        raise ValueError("backend must be a mapping.")
    return {str(manifest.get("primary_backend", "default")): backend}


def _discover() -> dict[str, tuple[Path, dict[str, Any]]]:
    results: dict[str, tuple[Path, dict[str, Any]]] = {}
    for manifest_path in sorted(MODELS_ROOT.glob("*/model.yml")):
        manifest = _read_manifest(manifest_path)
        alias = str(manifest["alias"]).strip()
        if not alias or alias in results:
            raise ValueError(f"Empty or duplicate model alias in {manifest_path}")
        results[alias] = (manifest_path, manifest)
    if not results:
        raise FileNotFoundError(f"No models/*/model.yml manifests found under {MODELS_ROOT}")
    return results


def _resolve_model_path(manifest_path: Path, manifest: dict[str, Any]) -> Path:
    value = Path(str(manifest["model"].get("path", ""))).expanduser()
    if not value.is_absolute():
        value = ROOT / value
    return value.resolve()


def _validate(alias: str, manifest_path: Path, manifest: dict[str, Any]) -> str:
    model_path = _resolve_model_path(manifest_path, manifest)
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Local config.json was not found: {model_path}")
    statuses = []
    for name, backend in _backend_specs(manifest).items():
        backend_name = backend.get("name")
        if backend_name == "tensorrt":
            artifact_value = str(backend.get("artifact_dir", "")).strip()
            programs = backend.get("programs", {})
            if not artifact_value or not isinstance(programs, dict) or not programs:
                raise ValueError(f"{alias}.{name} must declare artifact_dir and programs")
            artifact_dir = Path(artifact_value).expanduser()
            if not artifact_dir.is_absolute():
                artifact_dir = ROOT / artifact_dir
            build_manifest = artifact_dir / "manifest.json"
            if not build_manifest.is_file():
                raise FileNotFoundError(
                    f"{alias}.{name}: TensorRT AOT manifest is missing at {build_manifest}; "
                    "run the configured AOT build script first"
                )
            import json

            build_data = json.loads(build_manifest.read_text(encoding="utf-8"))
            if build_data.get("full_compilation_required") is not True:
                raise ValueError(f"{alias}.{name}: AOT manifest does not certify strict TensorRT compilation")
            missing = [item for item in programs.values() if not (artifact_dir / str(item)).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{alias}.{name}: missing TensorRT AOT program(s): {', '.join(map(str, missing))}"
                )
            statuses.append(f"{name}: strict TensorRT AOT artifacts")
            continue

        if backend_name == "tensorrt_llm":
            support = manifest["model"].get("trtllm_support")
            model_module = str(backend.get("model_module", "")).strip()
            if support in {"native", "custom"} and model_module:
                statuses.append(f"{name}: TensorRT-LLM provider {model_module} ({support})")
                continue
            if support == "custom_required":
                raise RuntimeError(f"{alias}.{name}: local TensorRT-LLM model implementation is still required")
            raise ValueError(f"{alias}.{name} must declare a ready model_module and supported trtllm_support mode")

        raise ValueError(
            f"{alias}.{name} declares unsupported backend.name={backend_name!r}; "
            "supported backends are 'tensorrt_llm' and 'tensorrt'."
        )
    return f"{alias}: valid local checkpoint; " + "; ".join(statuses)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="microformer")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List model packages")
    validate_parser = subparsers.add_parser("validate", help="Validate a model manifest and local checkpoint")
    validate_parser.add_argument("--model", required=True)
    serve_parser = subparsers.add_parser("serve", help="Serve a model through the MicroFormer API")
    serve_parser.add_argument("--model", required=True)
    serve_parser.add_argument("--host", default=os.environ.get("MICROFORMER_HOST", "127.0.0.1"))
    serve_parser.add_argument("--port", type=int, default=int(os.environ.get("MICROFORMER_PORT", "8012")))
    args = parser.parse_args(argv)

    try:
        models = _discover()
        if args.command == "list":
            for alias, (_, manifest) in models.items():
                backend_name = ",".join(
                    f"{name}:{config.get('name', 'unknown')}"
                    for name, config in _backend_specs(manifest).items()
                )
                support = manifest["model"].get("trtllm_support", "n/a")
                print(f"{alias}\t{manifest['display_name']}\t{backend_name}\t{support}")
            return 0
        if args.model not in models:
            raise ValueError(f"Unknown model {args.model!r}; choose from: {', '.join(models)}")
        manifest_path, manifest = models[args.model]
        status = _validate(args.model, manifest_path, manifest)
        if args.command == "validate":
            print(status)
            return 0
        import uvicorn
        from microformer.api.service import create_app_from_manifest

        uvicorn.run(create_app_from_manifest(manifest_path), host=args.host, port=args.port, log_level="info")
        return 0
    except Exception as exc:
        parser.exit(2, f"microformer: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
