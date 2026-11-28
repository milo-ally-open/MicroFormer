"""SAM3 checkpoint and runtime configuration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Sam3ModelSettings:
    """Resolved settings required by SAM3's TensorRT runtime."""

    model_path: Path
    artifact_dir: Path
    image_size: int = 1008
    dtype: str = "float16"
    score_threshold: float = 0.5
    mask_threshold: float = 0.5
    semantic_threshold: float = 0.5
    tracker_mask_threshold: float = 0.0
    max_video_frames: int = 50

    @classmethod
    def from_manifest(cls, manifest_path: str | Path) -> "Sam3ModelSettings":
        path = Path(manifest_path).resolve()
        value: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"SAM3 model.yml must contain a mapping: {path}")
        model = value.get("model", {})
        backend = value.get("backend", {})
        runtime = value.get("runtime", {})
        if not all(isinstance(item, dict) for item in (model, backend, runtime)):
            raise ValueError("SAM3 model.yml requires model, backend, and runtime mappings.")

        repo_root = path.parents[4]

        def resolve(raw: str) -> Path:
            target = Path(raw).expanduser()
            return (target if target.is_absolute() else repo_root / target).resolve()

        model_path = resolve(str(model.get("path", "")))
        artifact_dir = resolve(str(backend.get("artifact_dir", "")))
        if not model_path.is_dir():
            raise FileNotFoundError(f"Local SAM3 checkpoint directory was not found: {model_path}")
        if not artifact_dir:
            raise ValueError("backend.artifact_dir must point to the AOT artifact directory.")
        return cls(
            model_path=model_path,
            artifact_dir=artifact_dir,
            image_size=int(runtime.get("image_size", 1008)),
            dtype=str(runtime.get("dtype", "float16")),
            score_threshold=float(runtime.get("score_threshold", 0.5)),
            mask_threshold=float(runtime.get("mask_threshold", 0.5)),
            semantic_threshold=float(runtime.get("semantic_threshold", 0.5)),
            tracker_mask_threshold=float(runtime.get("tracker_mask_threshold", 0.0)),
            max_video_frames=int(runtime.get("max_video_frames", 50)),
        )
