# SAM3 Torch-TensorRT Design

> Proposal: [proposal.md](proposal.md) | Specification: [spec.md](spec.md) | Tasks: [tasks.md](tasks.md)

## Components

- `models/sam3/configuration_sam3.py` re-exports upstream SAM3 configuration classes.
- `models/sam3/modular_sam3.py` defines thin tensor-only export wrappers around upstream model classes; it does not duplicate their computation.
- `models/sam3/modeling_sam3.py` loads reference models for building and holds SAM3 runtime orchestration around compiled programs.
- `models/sam3/processing_sam3.py` reuses upstream image/video processors and serializes request/result data at the API boundary.
- `scripts/build_sam3.py` compiles and serializes AOT programs. Outputs live under ignored `artifacts/sam3/`.
- `backends/tensorrt.py` loads `.ep` programs and provides an inference backend lifecycle. It performs no build work.
- `api/annotation.py` owns the annotation HTTP contracts, request bounds, mask serialization, and video-session lifecycle.

## Execution flow

```text
local checkpoint -> build script -> strict Torch-TensorRT AOT programs
HTTP request -> SAM3 API -> processor -> TensorRT backend -> loaded AOT programs
                                      Python video/session control stays outside compiled graphs
```

The build uses the existing PyTorch/CUDA installation and the matching Torch-TensorRT release. Each compiled module is dry-run inspected before strict compilation. Unsupported graph regions are not silently accepted. Service startup verifies artifact presence and loads the serialized programs; it does not load a Transformers model for inference or invoke compilation.

Video predictor loops, prompt/session bookkeeping, frame selection, and post-processing remain in Python. Tensor-heavy frame modules are exported separately with explicit bounded input shapes. Returned frame indices preserve their source-video mapping.

## Failure behavior

- Invalid/missing local checkpoint: stop before model construction.
- Unsupported operation or full-compilation failure: identify the model component and stop the build; do not save a partially usable runtime manifest.
- Missing/mismatched artifact at server start: fail before accepting requests and state the required builder command.
- Invalid image/video, prompt, bounds, or session: return a client error; inference/runtime failures return a structured server error.
