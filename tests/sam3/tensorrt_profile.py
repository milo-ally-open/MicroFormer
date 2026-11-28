"""Profile one local SAM3 image forward pass with the TensorRT AOT backend."""

# Run from the repository root after building the AOT programs:
#   PYTHONPATH="$PWD/src" python tests/sam3/tensorrt_profile.py
# View the trace with: tensorboard --logdir=tests/sam3/profile

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
import yaml
from PIL import Image

from microformer.backends.tensorrt import TensorRTBackend
from microformer.models.sam3.processing_sam3 import Sam3ProcessorBundle


ROOT = Path(__file__).resolve().parents[2]
MODEL_PACKAGE = ROOT / "src" / "microformer" / "models" / "sam3"
MODEL_PATH = ROOT / "checkpoints" / "sam3"
MODEL_MANIFEST_PATH = MODEL_PACKAGE / "model.yml"
IMAGE_PATH = ROOT / "test.jpg"
TEXT_PROMPT = "person"
WARMUP_RUNS = 1
PROFILE_DIR = Path(__file__).resolve().parent / "profile" / "tensorrt"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This profiler captures CUDA operators, but CUDA is unavailable.")
    if not (MODEL_PATH / "config.json").is_file():
        raise FileNotFoundError(f"Local SAM3 checkpoint not found: {MODEL_PATH}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Profile image not found: {IMAGE_PATH}")
    if not MODEL_MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"SAM3 model manifest not found: {MODEL_MANIFEST_PATH}")

    manifest = yaml.safe_load(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    backend_config = manifest["backend"]
    artifact_value = Path(backend_config["artifact_dir"])
    artifact_dir = artifact_value if artifact_value.is_absolute() else ROOT / artifact_value
    # Load only the detector for this image profile; the tracker is not needed
    # and would reserve additional GPU memory.
    programs = {"sam3_detector": str(backend_config["programs"]["sam3_detector"])}

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    processor = Sam3ProcessorBundle(MODEL_PATH, image_size=int(manifest["runtime"].get("image_size", 1008)))
    backend = TensorRTBackend(artifact_dir, programs)
    try:
        processor.start()
        backend.start()
        with Image.open(IMAGE_PATH) as source:
            image = source.convert("RGB").copy()
        encoded = processor.prepare_image(
            image=image,
            text=TEXT_PROMPT,
            input_boxes=None,
            input_boxes_labels=None,
            device=backend.device,
        )
        inputs = (
            encoded["pixel_values"],
            encoded["input_ids"],
            encoded["attention_mask"],
            encoded["input_boxes"],
            encoded["input_boxes_labels"],
        )

        with torch.inference_mode():
            for _ in range(WARMUP_RUNS):
                outputs = backend.run("sam3_detector", *inputs)
        torch.cuda.synchronize()
        print("Warm-up complete; profiling the next SAM3 TensorRT forward pass.", flush=True)

        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
        started = perf_counter()
        with profiler, torch.inference_mode():
            outputs = backend.run("sam3_detector", *inputs)
            torch.cuda.synchronize()
        elapsed = perf_counter() - started

        trace = PROFILE_DIR / f"tensorrt-{datetime.now().strftime('%Y%m%d-%H%M%S')}.pt.trace.json"
        profiler.export_chrome_trace(str(trace))
        print(f"TensorRT output tensor shapes: {[tuple(value.shape) for value in outputs]}")
        print(f"Profiled forward pass: {elapsed:.3f}s")
        print(f"TensorBoard trace: {trace}")
    finally:
        backend.close()
        processor.close()


if __name__ == "__main__":
    main()
