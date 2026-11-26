"""Profile one Mage-VL image generation in the TensorRT-LLM executor."""

# Run from the repository root in the local inference environment:
#   python tests/mage_vl_4b/tensorrt_profile.py
# View the trace from this directory with: tensorboard --logdir=profile

from __future__ import annotations

import asyncio
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image


os.environ.setdefault("HWLOC_COMPONENTS", "-gl")
os.environ["TRTLLM_SKIP_KV_CACHE_ESTIMATION"] = "1"
os.environ["TLLM_LOAD_WEIGHTS_NUM_WORKERS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "checkpoints" / "sahilchachra-Mage-VL-AWQ"
IMAGE_PATH = REPO_ROOT / "test.jpg"
PROMPT = "请简要描述图片中的主要内容。"
MAX_NEW_TOKENS = 8
WARMUP_RUNS = 1
MAX_INPUT_LEN = 1024
MAX_SEQ_LEN = 1024
MAX_BATCH_SIZE = 1
MAX_NUM_TOKENS = 1024
MAX_KV_CACHE_TOKENS = 1024
MIN_IMAGE_PIXELS = 200704
MAX_IMAGE_PIXELS = 200704
PROFILE_DIR = Path(__file__).resolve().parent / "profile" / "tensorrtllm"


async def generate_one(
    llm: Any,
    sampling_params: Any,
    prompt: dict[str, Any],
    *,
    show_output: bool = True,
) -> None:
    previous_text = ""
    async for output in llm.generate_async(prompt, sampling_params, streaming=True):
        current_text = output.outputs[0].text
        delta = current_text[len(previous_text):] if current_text.startswith(previous_text) else current_text
        previous_text = current_text
        if delta and show_output:
            print(delta, end="", flush=True)
    if show_output:
        print()


def main() -> None:
    if not (MODEL_PATH / "config.json").is_file():
        raise FileNotFoundError(f"Mage-VL checkpoint not found: {MODEL_PATH}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Profile image not found: {IMAGE_PATH}")
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    from microformer.models.mage_vl_4b import modeling_mage_vl  # noqa: F401
    from microformer.models.mage_vl_4b.processing_mage_vl import _register_checkpoint_config
    from transformers import AutoProcessor

    _register_checkpoint_config(MODEL_PATH)
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
    )
    with Image.open(IMAGE_PATH) as source:
        image = source.convert("RGB").copy()
    prompt_text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt = {
        "prompt": prompt_text,
        "multi_modal_data": {"image": [image]},
        "mm_processor_kwargs": {
            "min_pixels": MIN_IMAGE_PIXELS,
            "max_pixels": MAX_IMAGE_PIXELS,
        },
    }

    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig

    llm = LLM(
        model=str(MODEL_PATH),
        trust_remote_code=True,
        checkpoint_format="HF",
        max_input_len=MAX_INPUT_LEN,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=MAX_BATCH_SIZE,
        max_num_tokens=MAX_NUM_TOKENS,
        disable_mm_encoder=False,
        kv_cache_config=KvCacheConfig(
            enable_block_reuse=False,
            max_tokens=MAX_KV_CACHE_TOKENS,
        ),
    )
    existing_traces = set(PROFILE_DIR.glob("trtllm-trace-*.json"))
    profile_started = False
    try:
        sampling_params = SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=0.0)
        for _ in range(WARMUP_RUNS):
            asyncio.run(generate_one(llm, sampling_params, prompt, show_output=False))
        print("Warm-up complete; profiling the next image generation.", flush=True)

        llm.start_profile(output_dir=str(PROFILE_DIR), activities=["CPU", "GPU"])
        profile_started = True
        asyncio.run(generate_one(llm, sampling_params, prompt))
    finally:
        if profile_started:
            llm.stop_profile()
        llm.shutdown()

    traces = sorted(set(PROFILE_DIR.glob("trtllm-trace-*.json")) - existing_traces)
    if not traces:
        raise FileNotFoundError(f"TensorRT-LLM did not write a trace under {PROFILE_DIR}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    renamed_traces = []
    for index, trace in enumerate(traces):
        target = PROFILE_DIR / f"tensorrtllm-{stamp}-rank-{index}.pt.trace.json"
        trace.replace(target)
        renamed_traces.append(target)
    for trace in renamed_traces:
        print(f"TensorBoard trace: {trace}")


if __name__ == "__main__":
    main()
