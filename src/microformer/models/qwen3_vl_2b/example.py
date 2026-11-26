"""Run a text-only or image-based smoke test with a local Qwen3-VL checkpoint."""

# Run from the repository root after activating the TRT-LLM environment:
# python -m microformer.models.qwen3_vl_2b.example
# export CUDA_HOME=/usr/local/cuda-13.4
# export PYTHONPATH="$PWD/src"
# export HWLOC_COMPONENTS=-gl

# python -m microformer.models.qwen3_vl_2b.example

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

# The standalone example does not load model.yml, so set the TRT-LLM option
# before importing its Python API. This skips the profiling forward used to
# estimate the KV-cache pool; TRT-LLM still creates the pool from runtime limits.
os.environ["TRTLLM_SKIP_KV_CACHE_ESTIMATION"] = "1"

# Edit these values when your checkpoint or test limits change.
MODEL_PATH = Path("checkpoints/Qwen3-VL-2B-Instruct-8964489")
TEXT_PROMPT = "你好，请用一句话介绍你自己。"
IMAGE_PROMPT = "请简要描述图片中的主要内容。"
# Leave this unset for text-only input. Uncomment the next line for image input.
IMAGE_PATH: Path | None = None
# IMAGE_PATH = Path("/mnt/e/workspace/MicroFormer/test.jpg")
HAS_IMAGE = IMAGE_PATH is not None and IMAGE_PATH.is_file()
DISABLE_MM_ENCODER = not HAS_IMAGE
MAX_NEW_TOKENS = 256
MAX_INPUT_LEN = 512
MAX_SEQ_LEN = 4096
MAX_BATCH_SIZE = 1
MAX_NUM_TOKENS = 1024
# Keep the KV pool to one bounded sequence on the 8-GiB GPU.
MAX_KV_CACHE_TOKENS = 4096
# Qwen3-VL defaults to a very large image budget. Bound the smoke-test image
# resolution so its vision encoder does not consume the remaining VRAM.
MIN_IMAGE_PIXELS = 224 * 224
MAX_IMAGE_PIXELS = 448 * 448


def build_prompt(model_path: Path) -> str | dict[str, Any]:
    if not HAS_IMAGE:
        if IMAGE_PATH is not None:
            print(f"Image not found at {IMAGE_PATH}; falling back to text-only input.", flush=True)
        return TEXT_PROMPT

    from PIL import Image
    from transformers import AutoProcessor

    with Image.open(IMAGE_PATH) as source:
        image = source.convert("RGB").copy()

    # TRT-LLM's Qwen input processor matches each image in multi_modal_data to
    # a <|vision_start|><|image_pad|><|vision_end|> span in the prompt. Use the
    # checkpoint's HF chat template so image markers and chat framing stay in
    # sync with the model.
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    prompt = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": IMAGE_PROMPT},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    return {
        "prompt": prompt,
        "multi_modal_data": {"image": [image]},
        "mm_processor_kwargs": {
            "min_pixels": MIN_IMAGE_PIXELS,
            "max_pixels": MAX_IMAGE_PIXELS,
        },
    }


async def generate_stream(llm: Any, sampling_params: Any, prompt: str | dict[str, Any]) -> None:
    previous_text = ""
    async for output in llm.generate_async(prompt, sampling_params, streaming=True):
        current_text = output.outputs[0].text
        if current_text.startswith(previous_text):
            new_text = current_text[len(previous_text):]
            previous_text = current_text
        else:
            new_text = current_text
            previous_text += current_text
        for character in new_text:
            print(character, end="", flush=True)
    print()


def main() -> None:
    model_path = MODEL_PATH.expanduser().resolve()
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Expected a local Hugging Face checkpoint with config.json: {model_path}")

    prompt = build_prompt(model_path)

    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig

    llm = LLM(
        model=str(model_path),
        max_input_len=MAX_INPUT_LEN,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        max_num_tokens=MAX_NUM_TOKENS,
        disable_mm_encoder=DISABLE_MM_ENCODER,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=MAX_KV_CACHE_TOKENS,
        ),
    )
    sampling_params = SamplingParams(max_tokens=MAX_NEW_TOKENS)
    asyncio.run(generate_stream(llm, sampling_params, prompt))


if __name__ == "__main__":
    main()
