"""Profile a pure Transformers + PyTorch WeVisOne-VL segmentation baseline.

Run from the repository root in the local inference environment:
  PYTHONPATH="$PWD/src" python tests/wevisone_vl_2b/transformer_profile.py

This follows the deployed request path but uses Hugging Face Transformers for
both generation and the teacher-forced feature pass, plus the official PyTorch
mask decoder. It does not load TensorRT-LLM or a Torch-TensorRT artifact.
View the trace from this directory with: tensorboard --logdir=profile
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText

from microformer.models.wevisone_vl_2b.configuration_wevisone_vl import WeVisOneConfig
from microformer.models.wevisone_vl_2b.decoder import build_mask_decoder_from_qwen
from microformer.models.wevisone_vl_2b.feature_bridge import (
    LastHiddenCapture,
    VisualFeatureCapture,
    extract_t_seg,
    per_sample_premerge_feature_maps,
)
from microformer.models.wevisone_vl_2b.modeling_wevisone_vl import parse_seg_boxes
from microformer.models.wevisone_vl_2b.processing_wevisone_vl import WeVisOneProcessor


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "checkpoints" / "wevisone-vl-2b"
IMAGE_PATH = REPO_ROOT / "test.jpg"
TASK = "segmentation"
QUERY = "a person speaking into a microphone"
MAX_NEW_TOKENS = 256
DTYPE = torch.bfloat16
DEVICE = torch.device("cuda:0")
MIN_IMAGE_PIXELS = 200704
MAX_IMAGE_PIXELS = 200704
FEATURE_GRID = 28
MAX_OBJECTS = 4
PROCESSOR_OPTIONS = {
    "min_pixels": MIN_IMAGE_PIXELS,
    "max_pixels": MAX_IMAGE_PIXELS,
}
PROFILE_DIR = Path(__file__).resolve().parent / "profile" / "transformer"
WARMUP_RUNS = 1


@contextmanager
def _profile_stage(name: str, timings: dict[str, list[float]]) -> Iterator[None]:
    """Time one synchronous stage and expose it as a Chrome-trace range."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        with torch.profiler.record_function(f"WeVisOne/TransformersBaseline/{name}"):
            yield
    finally:
        torch.cuda.synchronize()
        timings[name].append(time.perf_counter() - started)


def _move_inputs_to_device(
    encoded: Any,
    *,
    exclude_token_type_ids: bool = False,
) -> dict[str, torch.Tensor]:
    inputs: dict[str, torch.Tensor] = {}
    for key, value in encoded.items():
        if not isinstance(value, torch.Tensor) or (exclude_token_type_ids and key == "token_type_ids"):
            continue
        if key in {"pixel_values", "pixel_values_videos"} and value.is_floating_point():
            inputs[key] = value.to(device=DEVICE, dtype=DTYPE)
        else:
            inputs[key] = value.to(DEVICE)
    if "input_ids" in inputs:
        inputs.setdefault("attention_mask", torch.ones_like(inputs["input_ids"]))
    return inputs


def _load_decoder(model: Any, model_path: Path) -> tuple[Any, WeVisOneConfig]:
    sidecar_path = model_path / "mask_decoder.pt"
    sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=True)
    if not isinstance(sidecar, dict) or not isinstance(sidecar.get("state_dict"), dict):
        raise ValueError(f"Invalid official decoder checkpoint: {sidecar_path}")
    config = WeVisOneConfig.from_dict(sidecar.get("cfg"))
    decoder = build_mask_decoder_from_qwen(model, config)
    incompatible = decoder.load_state_dict(sidecar["state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Decoder weights do not match the released architecture: {incompatible}")
    decoder.to(device=DEVICE, dtype=torch.float32).eval()
    return decoder, config


def _decoder_image(image: Image.Image, image_size: int) -> torch.Tensor:
    array = np.asarray(
        image.convert("RGB").resize(
            (image_size, image_size),
            Image.Resampling.BICUBIC,
        ),
        dtype=np.float32,
    )
    return (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .contiguous()
        .div_(255.0)
        .unsqueeze(0)
        .to(device=DEVICE)
    )


def _run_request(
    image: Image.Image,
    processor: WeVisOneProcessor,
    model: Any,
    decoder: Any,
    decoder_config: WeVisOneConfig,
    seg_token_id: int,
    timings: dict[str, list[float]],
) -> dict[str, Any]:
    with _profile_stage("image_and_prompt_prepare", timings):
        request = processor.prepare_task(image, task=TASK, query=QUERY)
        messages = processor._messages(request.image, request.prompt)
        prompt_text = processor.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    with _profile_stage("transformers_input_encode", timings):
        encoded = processor.processor(
            text=[prompt_text],
            images=[request.image],
            min_pixels=MIN_IMAGE_PIXELS,
            max_pixels=MAX_IMAGE_PIXELS,
            return_tensors="pt",
        )
        inputs = _move_inputs_to_device(encoded, exclude_token_type_ids=True)

    generation_options: dict[str, Any] = {
        "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS,
        "repetition_penalty": 1.0,
        "use_cache": True,
    }
    im_end_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_token_id is not None and int(im_end_token_id) >= 0:
        generation_options["eos_token_id"] = int(im_end_token_id)
    if processor.tokenizer.pad_token_id is not None:
        generation_options["pad_token_id"] = int(processor.tokenizer.pad_token_id)

    with _profile_stage("transformers_generate", timings):
        generated = model.generate(**inputs, **generation_options)

    with _profile_stage("response_decode_and_box_parse", timings):
        prompt_length = int(inputs["input_ids"].shape[-1])
        generated_text = processor.processor.batch_decode(
            generated[:, prompt_length:],
            skip_special_tokens=False,
        )[0]
        response = (
            generated_text.split("<|im_end|>", 1)[0]
            .split("<|endoftext|>", 1)[0]
            .strip()
        )
        boxes = parse_seg_boxes(response)
    del generated, encoded, inputs

    if len(boxes) > MAX_OBJECTS:
        raise ValueError(
            f"The configured WeVisOne decoder supports at most {MAX_OBJECTS} objects; "
            f"received {len(boxes)}."
        )
    if not boxes:
        return {"response": response, "boxes": boxes, "mask_count": 0}

    with _profile_stage("teacher_input_encode", timings):
        teacher = processor.prepare_teacher_inputs(request, response)
        teacher = _move_inputs_to_device(teacher)
        grid_thw = teacher.get("image_grid_thw")
        if grid_thw is None:
            raise RuntimeError("WeVisOne processor did not return image_grid_thw.")

    old_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = False
    try:
        with _profile_stage("transformers_teacher_forced_forward", timings):
            with torch.inference_mode():
                with VisualFeatureCapture(
                    model,
                    feature_layers=decoder_config.vision_feature_layers,
                ) as visual_capture:
                    with LastHiddenCapture(model) as hidden_capture:
                        output = model(
                            **teacher,
                            output_hidden_states=False,
                            return_dict=True,
                            use_cache=False,
                        )
    finally:
        model.config.use_cache = old_use_cache

    hidden = hidden_capture.hidden
    if hidden is None:
        hidden = getattr(output, "last_hidden_state", None)
    if hidden is None:
        raise RuntimeError("Transformers returned no final hidden state for <OBJ> decoding.")

    with _profile_stage("feature_extract_and_resize", timings):
        t_seg = extract_t_seg(hidden, teacher["input_ids"], seg_token_id)[0]
        count = min(len(boxes), int(t_seg.shape[0]))
        if count == 0:
            return {"response": response, "boxes": boxes, "mask_count": 0}
        hidden_capture.hidden = None
        del hidden, output
        visual_maps = per_sample_premerge_feature_maps(
            visual_capture.premerge_features,
            decoder_config.vision_feature_layers,
            grid_thw,
            int(model.config.vision_config.spatial_merge_size),
        )[0]
        target_grid = (FEATURE_GRID, FEATURE_GRID)
        visual_maps = [
            torch.nn.functional.interpolate(
                feature.float(),
                size=target_grid,
                mode="bilinear",
                align_corners=False,
            )
            if tuple(feature.shape[-2:]) != target_grid
            else feature.float()
            for feature in visual_maps
        ]
        visual_capture.premerge_features.clear()
        t_seg = t_seg[:count].to(device=DEVICE, dtype=torch.float32)
        boxes_tensor = torch.tensor(boxes[:count], device=DEVICE, dtype=torch.float32)

    with _profile_stage("decoder_input_prepare", timings):
        decoder_image = _decoder_image(request.image, decoder_config.cnn_image_size)

    with _profile_stage("pytorch_mask_decoder", timings):
        with torch.inference_mode():
            logits = decoder.decode(
                decoder_image,
                visual_maps,
                t_seg,
                boxes_tensor,
                target_grid,
            )["mask_logits"]

    with _profile_stage("mask_restore", timings):
        restored = torch.nn.functional.interpolate(
            logits.sigmoid().float(),
            size=(request.source_size[1], request.source_size[0]),
            mode="bilinear",
            align_corners=False,
        )
        mask_count = int(restored.shape[0])
        del restored

    del hidden, output, visual_capture, t_seg, visual_maps, logits, teacher, grid_thw
    return {"response": response, "boxes": boxes, "mask_count": mask_count}


def _snapshot(timings: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
    return {
        name: {"calls": len(values), "total_s": sum(values), "samples_s": values.copy()}
        for name, values in sorted(timings.items())
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This baseline profiler needs CUDA to match the existing Transformers profiles.")
    if not (MODEL_PATH / "config.json").is_file() or not (MODEL_PATH / "mask_decoder.pt").is_file():
        raise FileNotFoundError(f"Expected config.json and mask_decoder.pt under {MODEL_PATH}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Profile image not found: {IMAGE_PATH}")

    torch.set_num_threads(4)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    processor = WeVisOneProcessor(MODEL_PATH, **PROCESSOR_OPTIONS)
    model: Any | None = None
    decoder: Any | None = None
    try:
        startup_started = time.perf_counter()
        processor.start()
        model = AutoModelForImageTextToText.from_pretrained(
            str(MODEL_PATH),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=DTYPE,
            device_map=0,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).eval()
        decoder, decoder_config = _load_decoder(model, MODEL_PATH)
        seg_token_id = int(processor.tokenizer.convert_tokens_to_ids("<OBJ>"))
        if seg_token_id < 0:
            raise RuntimeError("The local WeVisOne tokenizer does not contain the <OBJ> token.")
        torch.cuda.synchronize()
        startup_s = time.perf_counter() - startup_started

        with Image.open(IMAGE_PATH) as source:
            image = source.convert("RGB").copy()

        warmup_timings: dict[str, list[float]] = defaultdict(list)
        warmup_started = time.perf_counter()
        with torch.inference_mode():
            for _ in range(WARMUP_RUNS):
                _run_request(
                    image,
                    processor,
                    model,
                    decoder,
                    decoder_config,
                    seg_token_id,
                    warmup_timings,
                )
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - warmup_started
        print("Warm-up complete; profiling the next full segmentation request.", flush=True)

        torch.cuda.reset_peak_memory_stats()
        profile_timings: dict[str, list[float]] = defaultdict(list)
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )
        profiled_started = time.perf_counter()
        with profiler:
            with torch.inference_mode():
                result = _run_request(
                    image,
                    processor,
                    model,
                    decoder,
                    decoder_config,
                    seg_token_id,
                    profile_timings,
                )
            torch.cuda.synchronize()
        profiled_wall_s = time.perf_counter() - profiled_started

        trace_path = PROFILE_DIR / f"transformer-{stamp}.pt.trace.json"
        profiler.export_chrome_trace(str(trace_path))
        cuda_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
        summary = {
            "model": "wevisone-vl-2b",
            "baseline": "Transformers generation + Transformers feature pass + PyTorch decoder",
            "task": TASK,
            "query": QUERY,
            "image_size": {"width": image.width, "height": image.height},
            "image_pixel_budget": {"min": MIN_IMAGE_PIXELS, "max": MAX_IMAGE_PIXELS},
            "dtype": str(DTYPE),
            "device": str(DEVICE),
            "max_new_tokens": MAX_NEW_TOKENS,
            "warmup_runs": WARMUP_RUNS,
            "boxes": result["boxes"],
            "mask_count": result["mask_count"],
            "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
            "timings_s": {
                "runtime_startup": startup_s,
                "first_full_request_warmup": warmup_s,
                "first_request_stages": _snapshot(warmup_timings),
                "profiled_full_request_wall": profiled_wall_s,
                "profiled_request_stages": _snapshot(profile_timings),
            },
            "trace": str(trace_path),
        }
        summary_path = PROFILE_DIR / f"summary-{stamp}.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        print(f"Generated response: {result['response']}")
        print(f"Boxes: {len(result['boxes'])}; masks: {result['mask_count']}")
        print(f"Runtime startup: {startup_s:.2f}s")
        print(f"First full request (warm-up): {warmup_s:.2f}s")
        print(f"Profiled full request: {profiled_wall_s:.2f}s")
        for name, values in _snapshot(profile_timings).items():
            print(f"  {name}: {values['total_s']:.2f}s ({values['calls']} call(s))")
        print(f"TensorBoard trace: {trace_path}")
        print(f"Timing summary: {summary_path}")
    finally:
        processor.close()
        if decoder is not None:
            del decoder
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
