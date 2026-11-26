"""Call Mage-VL through TensorRT-LLM's PyTorch backend."""

# Run from the repository root in the TensorRT-LLM environment:
#   pip install -e "./src/microformer[mage-vl,trtllm]"
#   export CUDA_HOME=/usr/local/cuda-13.4
#   export PYTHONPATH="$PWD/src"
#   export HWLOC_COMPONENTS=-gl
#   python -m microformer.models.mage_vl_4b.example

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

# TRT-LLM skips its startup KV-cache profiling pass and allocates from the
# explicit limits below.
os.environ["TRTLLM_SKIP_KV_CACHE_ESTIMATION"] = "1"
# The 8 GiB WSL memory limit cannot hold concurrent per-layer unpack buffers.
os.environ["TLLM_LOAD_WEIGHTS_NUM_WORKERS"] = "1"

# Edit these values for a different local checkpoint or memory budget.
ROOT = Path(__file__).resolve().parents[4]
MODEL_PATH = ROOT / "checkpoints" / "sahilchachra-Mage-VL-AWQ"
TEXT_PROMPT = "你好，请用一句话介绍你自己。"
IMAGE_PROMPT = "请简要描述图片中的主要内容。"
# Keep None for text-only input. Uncomment the next line to ask about test.jpg.
IMAGE_PATH: Path | None = None
# IMAGE_PATH = ROOT / "test.jpg"
HAS_IMAGE = IMAGE_PATH is not None and IMAGE_PATH.is_file()
DISABLE_MM_ENCODER = not HAS_IMAGE
MAX_NEW_TOKENS = 8
MAX_INPUT_LEN = 1024
MAX_SEQ_LEN = 1024
MAX_BATCH_SIZE = 1
MAX_NUM_TOKENS = 1024
MAX_KV_CACHE_TOKENS = 1024
MIN_IMAGE_PIXELS = 200704
MAX_IMAGE_PIXELS = 200704


def build_prompt(model_path: Path) -> str | dict[str, Any]:
    from PIL import Image
    from transformers import AutoProcessor

    from .processing_mage_vl import _register_checkpoint_config

    _register_checkpoint_config(model_path)
    processor = AutoProcessor.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True
    )
    if not HAS_IMAGE:
        if IMAGE_PATH is not None:
            print(f"Image not found at {IMAGE_PATH}; using text-only input.", flush=True)
        return processor.apply_chat_template(
            [{"role": "user", "content": TEXT_PROMPT}],
            tokenize=False,
            add_generation_prompt=True,
        )

    with Image.open(IMAGE_PATH) as source:
        image = source.convert("RGB").copy()
    prompt = processor.apply_chat_template(
        [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": IMAGE_PROMPT}],
        }],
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
        delta = current_text[len(previous_text):] if current_text.startswith(previous_text) else current_text
        previous_text = current_text
        for character in delta:
            print(character, end="", flush=True)
    print()


def main() -> None:
    model_path = MODEL_PATH.expanduser().resolve()
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Expected a local Hugging Face checkpoint: {model_path}")

    # Import this model package before LLM so its out-of-tree provider is
    # registered in the parent and TRT-LLM worker processes.
    from . import modeling_mage_vl  # noqa: F401

    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig

    prompt = build_prompt(model_path)
    llm = LLM(
        model=str(model_path),
        trust_remote_code=True,
        checkpoint_format="HF",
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
    sampling_params = SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0.0)
    asyncio.run(generate_stream(llm, sampling_params, prompt))


if __name__ == "__main__":
    main()
