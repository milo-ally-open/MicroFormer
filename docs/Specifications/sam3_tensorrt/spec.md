# SAM3 TensorRT Behavior Specification

> Proposal: [proposal.md](proposal.md) | Design: [design.md](design.md) | Tasks: [tasks.md](tasks.md)

## REQ-01: Build and load AOT programs

- **AC-01.1** A build command loads only the local SAM3 checkpoint and writes versioned Torch-TensorRT AOT artifacts outside the Python package source tree.
- **AC-01.2** The build first reports Torch-TensorRT's dry-run partition and then compiles required tensor modules with `require_full_compilation=True`; unsupported operations fail with actionable diagnostics.
- **AC-01.3** Service startup loads existing artifacts only. Missing or incompatible artifacts fail startup with the build command; startup never invokes the compiler or falls back to a Transformers model forward.
- **AC-01.4** The current supported Torch-TensorRT release is selected to match the already-installed PyTorch/CUDA/Python tuple without replacing PyTorch or recreating the environment.

## REQ-02: Image APIs

- **AC-02.1** `POST /v1/image/pcs` accepts an image and text concept and returns detected instance boxes, confidence scores, and masks.
- **AC-02.2** `POST /v1/image/pvs` accepts an image and positive/negative point and/or box prompts and returns segmentation masks and scores.
- **AC-02.3** Responses include original image dimensions and boxes in absolute `xyxy` coordinates; masks use a documented compact JSON encoding.

## REQ-03: Video APIs

- **AC-03.1** Text-prompt video segmentation returns frame indices, tracked object IDs, boxes, scores, and masks.
- **AC-03.2** Interactive video tracking accepts point/box prompts on selected frames and propagates tracker state over a bounded frame range.
- **AC-03.3** Stateful tracking exposes create, prompt/update, propagate/read, and delete session operations. Session state is released on deletion and service shutdown.
- **AC-03.4** Frame sampling retains source frame indices so every returned result maps to the original video timeline.

## REQ-04: Runtime and compatibility

- **AC-04.1** The new `tensorrt` backend is isolated from the existing `tensorrt_llm` backend and selects only model/API capabilities declared by `model.yml`.
- **AC-04.2** Transformers model classes are used to load/reference the checkpoint during AOT building. Serving reuses processor/tokenizer utilities only and executes neural modules through serialized Torch-TensorRT programs.
- **AC-04.3** `lyginfer` receives the same implementation and documentation with its own package, launcher, and CLI names; neither copy receives model checkpoint files.
