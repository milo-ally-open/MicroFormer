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
    for name in ("alias", "display_name", "model", "backend", "generation", "api", "processor_factory"):
        if name not in value:
            raise ValueError(f"model.yml is missing {name!r}: {path}")
    if not isinstance(value["model"], dict) or not isinstance(value["backend"], dict):
        raise ValueError(f"model and backend entries must be mappings: {path}")
    return value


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
    backend_name = manifest["backend"].get("name")
    if backend_name == "tensorrt":
        artifact_value = str(manifest["backend"].get("artifact_dir", "")).strip()
        programs = manifest["backend"].get("programs", {})
        if not artifact_value or not isinstance(programs, dict) or not programs:
            raise ValueError(f"{alias} must declare backend.artifact_dir and backend.programs")
        artifact_dir = Path(artifact_value).expanduser()
        if not artifact_dir.is_absolute():
            artifact_dir = ROOT / artifact_dir
        build_manifest = artifact_dir / "manifest.json"
        if not build_manifest.is_file():
            raise FileNotFoundError(
                f"{alias}: TensorRT AOT manifest is missing at {build_manifest}; "
                "run python scripts/build_sam3.py first"
            )
        import json
        build_data = json.loads(build_manifest.read_text(encoding="utf-8"))
        if build_data.get("full_compilation_required") is not True:
            raise ValueError(f"{alias}: AOT manifest does not certify strict TensorRT compilation")
        missing = [name for name in programs.values() if not (artifact_dir / str(name)).is_file()]
        if missing:
            raise FileNotFoundError(f"{alias}: missing TensorRT AOT program(s): {', '.join(map(str, missing))}")
        return f"{alias}: valid local checkpoint and strict TensorRT AOT artifacts"
    if backend_name != "tensorrt_llm":
        raise ValueError(
            f"{alias} declares unsupported backend.name={backend_name!r}; "
            "supported backends are 'tensorrt_llm' and 'tensorrt'."
        )
    support = manifest["model"].get("trtllm_support")
    model_module = str(manifest["backend"].get("model_module", "")).strip()
    if support in {"native", "custom"} and model_module:
        return f"{alias}: valid local checkpoint; model provider imports through {model_module} ({support})"
    if support == "custom_required":
        return f"{alias}: checkpoint found; local TensorRT-LLM model implementation is still required"
    raise ValueError(f"{alias} must declare a ready local backend.model_module and a supported trtllm_support mode")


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
                backend_name = manifest["backend"].get("name", "unknown")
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
