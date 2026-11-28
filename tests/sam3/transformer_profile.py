"""Profile one local SAM3 image forward pass with native Transformers."""

# Run from the repository root:
#   PYTHONPATH="$PWD/src" python tests/sam3/transformer_profile.py
# View the trace with: tensorboard --logdir=tests/sam3/profile

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from transformers import Sam3Config, Sam3Model, Sam3Processor, Sam3VideoConfig


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "checkpoints" / "sam3"
IMAGE_PATH = ROOT / "test.jpg"
TEXT_PROMPT = "person"
DTYPE = torch.float16
SCORE_THRESHOLD = 0.5
MASK_THRESHOLD = 0.5
WARMUP_RUNS = 1
PROFILE_DIR = Path(__file__).resolve().parent / "profile" / "transformer"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This profiler captures CUDA operators, but CUDA is unavailable.")
    if not (MODEL_PATH / "config.json").is_file():
        raise FileNotFoundError(f"Local SAM3 checkpoint not found: {MODEL_PATH}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Profile image not found: {IMAGE_PATH}")

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    processor = Sam3Processor.from_pretrained(MODEL_PATH, local_files_only=True)
    video_config = Sam3VideoConfig.from_pretrained(MODEL_PATH, local_files_only=True)
    detector_config = video_config.detector_config
    if isinstance(detector_config, dict):
        detector_config = Sam3Config(**detector_config)
    model = Sam3Model.from_pretrained(
        MODEL_PATH,
        config=detector_config,
        local_files_only=True,
        dtype=DTYPE,
        low_cpu_mem_usage=True,
    ).to(device="cuda", dtype=DTYPE).eval()

    with Image.open(IMAGE_PATH) as source:
        image = source.convert("RGB").copy()
    encoded = processor(images=image, text=TEXT_PROMPT, return_tensors="pt")
    inputs = {
        name: value.to("cuda")
        for name, value in encoded.items()
        if isinstance(value, torch.Tensor)
    }
    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=DTYPE)
    inputs.setdefault("input_boxes", torch.zeros((1, 1, 4), device="cuda", dtype=DTYPE))
    inputs.setdefault("input_boxes_labels", torch.full((1, 1), -10, device="cuda", dtype=torch.int32))

    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(**inputs)
    torch.cuda.synchronize()
    print("Warm-up complete; profiling the next SAM3 image forward pass.", flush=True)

    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    )
    started = perf_counter()
    with profiler, torch.inference_mode():
        outputs = model(**inputs)
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    result = processor.post_process_instance_segmentation(
        outputs,
        threshold=SCORE_THRESHOLD,
        mask_threshold=MASK_THRESHOLD,
        target_sizes=[(image.height, image.width)],
    )[0]

    trace = PROFILE_DIR / f"transformer-{datetime.now().strftime('%Y%m%d-%H%M%S')}.pt.trace.json"
    profiler.export_chrome_trace(str(trace))
    print(f"Detected instances: {len(result['scores'])}")
    print(f"Profiled forward pass: {elapsed:.3f}s")
    print(f"TensorBoard trace: {trace}")


if __name__ == "__main__":
    main()
