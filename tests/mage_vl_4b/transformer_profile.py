"""Profile one Mage-VL image generation with Transformers and torch.profiler."""

# Run from the repository root in the local inference environment:
#   python tests/mage_vl_4b/transformer_profile.py
# View the trace from this directory with: tensorboard --logdir=profile

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "checkpoints" / "sahilchachra-Mage-VL-AWQ"
IMAGE_PATH = REPO_ROOT / "test.jpg"
PROMPT = "请简要描述图片中的主要内容。"
MAX_NEW_TOKENS = 8
WARMUP_RUNS = 1
DTYPE = torch.bfloat16
MAX_IMAGE_PIXELS = 200704
PROFILE_DIR = Path(__file__).resolve().parent / "profile" / "transformer"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This profiler is intended to capture CUDA operators, but CUDA is unavailable.")
    if not (MODEL_PATH / "config.json").is_file():
        raise FileNotFoundError(f"Mage-VL checkpoint not found: {MODEL_PATH}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Profile image not found: {IMAGE_PATH}")

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        dtype=DTYPE,
        device_map=0,
        attn_implementation="eager",
    ).eval()

    with Image.open(IMAGE_PATH) as source:
        image = source.convert("RGB").copy()
    prompt_text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = processor(
        text=[prompt_text],
        images=[image],
        max_pixels=MAX_IMAGE_PIXELS,
        return_tensors="pt",
    )
    device = model.get_input_embeddings().weight.device
    inputs = {}
    for key, value in encoded.items():
        if not isinstance(value, torch.Tensor):
            inputs[key] = value
        elif key in {"pixel_values", "pixel_values_videos"} and value.is_floating_point():
            inputs[key] = value.to(device=device, dtype=model.dtype)
        else:
            inputs[key] = value.to(device)
    inputs.setdefault("attention_mask", torch.ones_like(inputs["input_ids"]))

    # Initialize lazy CUDA kernels and generation state before capturing a trace.
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
    torch.cuda.synchronize()
    print("Warm-up complete; profiling the next image generation.", flush=True)

    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    )
    with profiler:
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        torch.cuda.synchronize()

    trace_path = PROFILE_DIR / f"transformer-{datetime.now().strftime('%Y%m%d-%H%M%S')}.pt.trace.json"
    profiler.export_chrome_trace(str(trace_path))
    new_tokens = output[:, inputs["input_ids"].shape[-1]:]
    generated_text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    print(f"Generated text: {generated_text}")
    print(f"TensorBoard trace: {trace_path}")


if __name__ == "__main__":
    main()
