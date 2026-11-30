"""Run WeVisOne-VL locally through TensorRT-LLM and Torch-TensorRT."""

# Run from the repository root in the WSL trtllm-1.3.0 environment:
#   CUDA_HOME=/usr/local/cuda-13.4 PYTHONPATH="$PWD/src" \
#     python -m microformer.models.wevisone_vl_2b.example
# Edit the constants below to select another local image or task. This example
# calls the model runtime directly and does not start or call an HTTP service.

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
os.environ.setdefault("HWLOC_COMPONENTS", "-gl")

from microformer.backends.tensorrt import TensorRTBackend
from microformer.backends.tensorrt_llm import TensorRTLLMBackend
from microformer.models.wevisone_vl_2b.modeling_wevisone_vl import WeVisOneTensorRTRuntime
from microformer.models.wevisone_vl_2b.processing_wevisone_vl import WeVisOneProcessor


ROOT = Path(__file__).resolve().parents[4]
MODEL_PATH = ROOT / "checkpoints" / "wevisone-vl-2b"
ARTIFACT_DIR = ROOT / "artifacts" / "wevisone_vl_2b"
IMAGE_PATH = ROOT / "test.jpg"
OUTPUT_DIR = ROOT / "outputs" / "wevisone_vl_2b"

TASK = "segmentation"  # detection | referring | segmentation | matting | ocr | freeform
QUERY = "a person speaking into a microphone"
MAX_NEW_TOKENS = 256

PROCESSOR_OPTIONS = {
    "min_pixels": 200704,
    "max_pixels": 200704,
}
GENERATION_DEFAULTS = {
    "max_new_tokens": MAX_NEW_TOKENS,
    "temperature": 0.0,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.0,
    "skip_special_tokens": False,
    "stop": ["<|im_end|>"],
}
BACKEND_OPTIONS = {
    "max_batch_size": 1,
    "max_input_len": 768,
    "max_seq_len": 1536,
    "max_num_tokens": 768,
    "kv_cache_config": {"enable_block_reuse": False, "max_tokens": 1536},
}
RUNTIME_OPTIONS = {
    "feature_device": "cpu",
    "feature_dtype": "bfloat16",
    "feature_threads": 4,
    "feature_grid": 28,
    "decoder_program": "mask_decoder",
    "max_new_tokens": MAX_NEW_TOKENS,
    "max_objects": 4,
}


def save_result(image: Image.Image, result, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    source = image.convert("RGB")
    visual = np.asarray(source, dtype=np.float32).copy()
    if result.masks:
        mask = result.masks[0] >= 0.5
        color = np.array([40.0, 190.0, 255.0], dtype=np.float32)
        visual[mask] = visual[mask] * 0.45 + color * 0.55
    rendered = Image.fromarray(np.clip(visual, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(rendered)
    width, height = source.size
    for box in result.boxes:
        draw.rectangle(
            (box[0] * width, box[1] * height, box[2] * width, box[3] * height),
            outline=(255, 80, 50),
            width=3,
        )
    rendered.save(output_dir / "prediction.png")
    (output_dir / "result.json").write_text(
        json.dumps(
            {
                "task": TASK,
                "query": QUERY,
                "response": result.response,
                "boxes_xyxy_normalized": result.boxes,
                "mask_count": len(result.masks),
                "latency_s": result.latency_s,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    model_path = MODEL_PATH.resolve()
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Expected local WeVisOne-VL-2B checkpoint: {model_path}")
    if not (model_path / "mask_decoder.pt").is_file():
        raise FileNotFoundError(f"Expected official mask decoder sidecar: {model_path / 'mask_decoder.pt'}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Choose a local example image first: {IMAGE_PATH}")

    processor = WeVisOneProcessor(model_path, **PROCESSOR_OPTIONS)
    backends = {
        "vlm": TensorRTLLMBackend(
            model_path,
            runtime_options=BACKEND_OPTIONS,
            runtime_environment={
                "TRTLLM_SKIP_KV_CACHE_ESTIMATION": "1",
                "HWLOC_COMPONENTS": "-gl",
            },
            sampling_defaults=GENERATION_DEFAULTS,
            model_module="microformer.models.qwen3_vl_2b.modeling_qwen3_vl",
        ),
        "pixel_decoder": TensorRTBackend(
            ARTIFACT_DIR,
            {"mask_decoder": "wevisone_mask_decoder.pt2"},
            device="cuda:0",
        ),
    }
    runtime = WeVisOneTensorRTRuntime(
        backends=backends,
        processor=processor,
        model_path=model_path,
        runtime_options=RUNTIME_OPTIONS,
    )

    started: list[object] = []
    try:
        processor.start()
        for backend in backends.values():
            backend.start()
            started.append(backend)
        runtime.start()
        with Image.open(IMAGE_PATH) as source:
            image = source.convert("RGB").copy()
        result = runtime.predict(
            image,
            task=TASK,
            query=QUERY,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        save_result(image, result, OUTPUT_DIR)
        print(f"Task: {TASK}")
        print(f"Response: {result.response}")
        print(f"Boxes: {result.boxes}")
        print(f"Masks: {len(result.masks)}")
        print(f"Elapsed: {result.latency_s:.2f}s")
        print(f"Saved: {OUTPUT_DIR / 'prediction.png'}")
    finally:
        runtime.close()
        for backend in reversed(started):
            backend.close()
        processor.close()


if __name__ == "__main__":
    main()
