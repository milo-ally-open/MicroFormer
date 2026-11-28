"""Runtime adapter for offline Torch-TensorRT AOT programs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from microformer.api.contracts import BackendError


class TensorRTBackendError(BackendError):
    """Raised when an AOT TensorRT program cannot be loaded or executed."""


class TensorRTBackend:
    """Load and invoke saved Torch-TensorRT programs; never compiles at runtime."""

    backend_name = "tensorrt"

    def __init__(
        self,
        artifact_dir: str | Path,
        programs: dict[str, str],
        *,
        device: str = "cuda:0",
    ) -> None:
        self.artifact_dir = Path(artifact_dir).expanduser().resolve()
        self.programs = dict(programs)
        self.device_name = device
        self._torch: Any | None = None
        self._modules: dict[str, Any] = {}

    @property
    def device(self):
        if self._torch is None:
            raise TensorRTBackendError("TensorRT backend has not been started.")
        return self._torch.device(self.device_name)

    @property
    def is_started(self) -> bool:
        return bool(self._modules)

    def start(self) -> None:
        if self._modules:
            return
        manifest_path = self.artifact_dir / "manifest.json"
        if not manifest_path.is_file():
            raise TensorRTBackendError(
                f"TensorRT AOT manifest is missing: {manifest_path}. Build the model with scripts/build_sam3.py first."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("full_compilation_required") is not True:
            raise TensorRTBackendError("AOT manifest does not guarantee full TensorRT compilation.")
        try:
            import torch
            import torch_tensorrt  # noqa: F401 - registers Torch-TensorRT program operators
        except ImportError as exc:
            raise TensorRTBackendError(
                "The Torch-TensorRT runtime is required. Install the sam3-tensorrt optional dependencies."
            ) from exc
        if not torch.cuda.is_available():
            raise TensorRTBackendError("The configured TensorRT backend requires a CUDA device.")
        self._torch = torch
        for name, filename in self.programs.items():
            path = self.artifact_dir / filename
            if not path.is_file():
                self._modules.clear()
                raise TensorRTBackendError(f"TensorRT AOT program '{name}' is missing: {path}")
            try:
                # ExportedProgram modules are already captured with the builder's
                # eval-mode graph; GraphModule.eval() is intentionally unsupported.
                module = torch.export.load(str(path)).module().to(self.device)
            except Exception as exc:
                self._modules.clear()
                self._torch = None
                raise TensorRTBackendError(f"Could not load TensorRT AOT program '{name}': {exc}") from exc
            self._modules[name] = module

    def run(self, program: str, *inputs: Any) -> Any:
        if not self._modules:
            raise TensorRTBackendError("TensorRT backend has not been started.")
        try:
            module = self._modules[program]
        except KeyError as exc:
            raise TensorRTBackendError(f"No loaded TensorRT program named {program!r}.") from exc
        try:
            with self._torch.inference_mode():
                return module(*inputs)
        except Exception as exc:
            raise TensorRTBackendError(f"TensorRT program '{program}' failed: {exc}") from exc

    def close(self) -> None:
        self._modules.clear()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
        self._torch = None
