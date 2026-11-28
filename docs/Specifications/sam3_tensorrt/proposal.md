# Proposal: SAM3 through Torch-TensorRT AOT

> Specification: [spec.md](spec.md) | Design: [design.md](design.md) | Tasks: [tasks.md](tasks.md)

## Source and goal

The user approved an AOT deployment path for the locally available SAM3 checkpoint. The goal is to expose SAM3 image and video capabilities through MicroFormer while keeping model execution in TensorRT and keeping the existing TensorRT-LLM backend unchanged.

## Scope

- Add a Transformers-style `models/sam3` package that reuses upstream configuration, model, and processor implementations.
- Add an offline Torch-TensorRT builder that saves AOT programs and refuses PyTorch fallback for compiled compute modules.
- Add a dedicated TensorRT backend that loads saved programs at service start and never compiles during serving.
- Expose image concept segmentation, image visual-prompt segmentation, video concept tracking, and interactive video tracking APIs.
- Mirror the completed project changes into the local `lyginfer` copy while adapting package and CLI names.

## Non-goals

- Replacing or modifying the TensorRT-LLM backend used by the existing language models.
- Docker deployment, driver replacement, rebuilding the Python environment, or runtime engine compilation.
- Reimplementing SAM3's model architecture or processor when an upstream Transformers implementation is available.
- Claiming full TensorRT execution if any compiled subgraph falls back to eager PyTorch.
