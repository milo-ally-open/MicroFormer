"""Profile the deployed WeVisOne hybrid inference path.

Run from the repository root in the WSL ``trtllm-1.3.0`` environment:
  CUDA_HOME=/usr/local/cuda-13.4 PYTHONPATH="$PWD/src" \
    python tests/wevisone_vl_2b/tensorrt_profile.py

The script warms up the full request once, records the next end-to-end request
and its TensorRT-LLM executor trace, then writes a separate PyTorch trace for
the Transformers teacher-forced feature pass and Torch-TensorRT mask decoder.
View the traces with: tensorboard --logdir=tests/wevisone_vl_2b/profile
"""

from __future__ import annotations

import functools
import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from PIL import Image


os.environ.setdefault("HWLOC_COMPONENTS", "-gl")
os.environ["TRTLLM_SKIP_KV_CACHE_ESTIMATION"] = "1"

from microformer.backends.tensorrt import TensorRTBackend
from microformer.backends.tensorrt_llm import TensorRTLLMBackend
from microformer.models.wevisone_vl_2b.example import (
    ARTIFACT_DIR,
    BACKEND_OPTIONS,
    GENERATION_DEFAULTS,
    IMAGE_PATH,
    MAX_NEW_TOKENS,
    MODEL_PATH,
    PROCESSOR_OPTIONS,
    QUERY,
    RUNTIME_OPTIONS,
    TASK,
)
from microformer.models.wevisone_vl_2b.modeling_wevisone_vl import WeVisOneTensorRTRuntime
from microformer.models.wevisone_vl_2b.processing_wevisone_vl import WeVisOneProcessor


TEST_DIR = Path(__file__).resolve().parent
PROFILE_ROOT = TEST_DIR / "profile"
TRTLLM_PROFILE_DIR = PROFILE_ROOT / "tensorrtllm"
TORCH_PROFILE_DIR = PROFILE_ROOT / "transformer"
WARMUP_RUNS = 1


class StageRecorder:
    """Collect inclusive wall times and add matching Chrome-trace ranges."""

    def __init__(self, torch: Any) -> None:
        self.torch = torch
        self.samples: dict[str, list[float]] = defaultdict(list)

    def _synchronize(self) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        # TRT-LLM generation and the CPU feature pass are blocking calls. The
        # AOT decoder may enqueue CUDA work, so bracket only that stage with a
        # device sync to attribute its actual execution time without inserting
        # synchronization points throughout the request.
        synchronize = name == "torch_tensorrt_decoder"
        if synchronize:
            self._synchronize()
        started = time.perf_counter()
        try:
            with self.torch.profiler.record_function(f"WeVisOne/{name}"):
                yield
        finally:
            if synchronize:
                self._synchronize()
            self.samples[name].append(time.perf_counter() - started)

    def clear(self) -> None:
        self.samples.clear()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "calls": len(values),
                "total_s": sum(values),
                "samples_s": values.copy(),
            }
            for name, values in sorted(self.samples.items())
        }


def _patch_method(
    target: Any,
    method_name: str,
    stage_name: str,
    recorder: StageRecorder,
    restorers: list[Any],
) -> None:
    original = getattr(target, method_name)
    had_instance_value = method_name in vars(target)
    instance_value = vars(target).get(method_name)

    @functools.wraps(original)
    def timed(*args: Any, **kwargs: Any) -> Any:
        with recorder.measure(stage_name):
            return original(*args, **kwargs)

    setattr(target, method_name, timed)

    def restore() -> None:
        if had_instance_value:
            setattr(target, method_name, instance_value)
        else:
            delattr(target, method_name)

    restorers.append(restore)


def _install_stage_recorders(runtime: Any, recorder: StageRecorder) -> list[Any]:
    restorers: list[Any] = []
    _patch_method(runtime.processor, "prepare_task", "image_prepare", recorder, restorers)
    _patch_method(
        runtime.processor,
        "prepare_teacher_inputs",
        "teacher_input_prepare",
        recorder,
        restorers,
    )
    _patch_method(runtime.vlm_backend, "generate", "trtllm_generate", recorder, restorers)
    _patch_method(runtime, "_decode_masks", "mask_decode_total", recorder, restorers)
    _patch_method(runtime.decoder_backend, "run", "torch_tensorrt_decoder", recorder, restorers)
    _patch_method(runtime, "_restore_mask", "mask_restore", recorder, restorers)

    original_load = runtime._load_feature_model
    had_load_instance_value = "_load_feature_model" in vars(runtime)
    load_instance_value = vars(runtime).get("_load_feature_model")
    forward_models: set[int] = set()

    @functools.wraps(original_load)
    def timed_load(*args: Any, **kwargs: Any) -> Any:
        with recorder.measure("transformers_feature_model_load"):
            model = original_load(*args, **kwargs)
        if id(model) not in forward_models:
            original_forward = model.forward
            had_forward_instance_value = "forward" in vars(model)
            forward_instance_value = vars(model).get("forward")

            @functools.wraps(original_forward)
            def timed_forward(*forward_args: Any, **forward_kwargs: Any) -> Any:
                with recorder.measure("transformers_teacher_forced_forward"):
                    return original_forward(*forward_args, **forward_kwargs)

            model.forward = timed_forward
            forward_models.add(id(model))

            def restore_forward(
                model: Any = model,
                had_value: bool = had_forward_instance_value,
                old_value: Any = forward_instance_value,
            ) -> None:
                if had_value:
                    model.forward = old_value
                else:
                    delattr(model, "forward")

            restorers.append(restore_forward)
        return model

    runtime._load_feature_model = timed_load

    def restore_load() -> None:
        if had_load_instance_value:
            runtime._load_feature_model = load_instance_value
        else:
            delattr(runtime, "_load_feature_model")

    restorers.append(restore_load)
    return restorers


def _build_runtime() -> tuple[WeVisOneProcessor, dict[str, Any], WeVisOneTensorRTRuntime]:
    processor = WeVisOneProcessor(MODEL_PATH, **PROCESSOR_OPTIONS)
    backends = {
        "vlm": TensorRTLLMBackend(
            MODEL_PATH,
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
        model_path=MODEL_PATH,
        runtime_options=RUNTIME_OPTIONS,
    )
    return processor, backends, runtime


def _rename_trtllm_traces(directory: Path, previous: set[Path], stamp: str) -> list[Path]:
    traces = sorted(set(directory.glob("trtllm-trace-*.json")) - previous)
    if not traces:
        raise FileNotFoundError(f"TensorRT-LLM did not write a trace under {directory}")
    renamed: list[Path] = []
    for rank, trace in enumerate(traces):
        target = directory / f"tensorrtllm-{stamp}-rank-{rank}.pt.trace.json"
        trace.replace(target)
        renamed.append(target)
    return renamed


def _profile_stages(
    torch: Any,
    runtime: Any,
    inputs: Any,
    response: str,
    boxes: list[list[float]],
    recorder: StageRecorder,
    trace_path: Path,
) -> tuple[float, dict[str, dict[str, Any]], int]:
    recorder.clear()
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    )
    started = time.perf_counter()
    with profiler:
        with torch.inference_mode():
            masks = runtime._decode_masks(inputs, response, boxes)
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    profiler.export_chrome_trace(str(trace_path))
    return elapsed, recorder.snapshot(), len(masks)


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This profiler needs CUDA for TensorRT-LLM and the Torch-TensorRT decoder.")
    if not (MODEL_PATH / "config.json").is_file():
        raise FileNotFoundError(f"WeVisOne checkpoint not found: {MODEL_PATH}")
    if not (MODEL_PATH / "mask_decoder.pt").is_file():
        raise FileNotFoundError(f"WeVisOne mask decoder checkpoint not found: {MODEL_PATH / 'mask_decoder.pt'}")
    if not (ARTIFACT_DIR / "manifest.json").is_file():
        raise FileNotFoundError(f"Torch-TensorRT artifacts not found: {ARTIFACT_DIR}")
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Profile image not found: {IMAGE_PATH}")

    PROFILE_ROOT.mkdir(parents=True, exist_ok=True)
    TRTLLM_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    TORCH_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    processor, backends, runtime = _build_runtime()
    started_backends: list[Any] = []
    restorers: list[Any] = []
    recorder = StageRecorder(torch)
    startup_started = time.perf_counter()
    try:
        processor.start()
        for backend in backends.values():
            backend.start()
            started_backends.append(backend)
        runtime.start()
        torch.cuda.synchronize()
        startup_s = time.perf_counter() - startup_started
        restorers = _install_stage_recorders(runtime, recorder)

        with Image.open(IMAGE_PATH) as source:
            image = source.convert("RGB").copy()

        warmup_started = time.perf_counter()
        with torch.inference_mode():
            for _ in range(WARMUP_RUNS):
                warmup_result = runtime.predict(
                    image,
                    task=TASK,
                    query=QUERY,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - warmup_started
        warmup_stages = recorder.snapshot()
        print("Warm-up complete; the first call also loads the lazy Transformers feature model.", flush=True)

        recorder.clear()
        torch.cuda.reset_peak_memory_stats()
        previous_traces = set(TRTLLM_PROFILE_DIR.glob("trtllm-trace-*.json"))
        with runtime.vlm_backend.profile(TRTLLM_PROFILE_DIR):
            profiled_started = time.perf_counter()
            with torch.inference_mode():
                result = runtime.predict(
                    image,
                    task=TASK,
                    query=QUERY,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
            torch.cuda.synchronize()
            profiled_wall_s = time.perf_counter() - profiled_started
        profiled_stages = recorder.snapshot()
        cuda_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
        trtllm_traces = _rename_trtllm_traces(TRTLLM_PROFILE_DIR, previous_traces, stamp)

        torch_trace: Path | None = None
        decoder_profile_s: float | None = None
        decoder_stages: dict[str, dict[str, Any]] = {}
        decoder_mask_count: int | None = None
        if result.boxes:
            torch_trace = TORCH_PROFILE_DIR / f"transformer-{stamp}.pt.trace.json"
            profile_inputs = processor.prepare_task(image, task=TASK, query=QUERY)
            decoder_profile_s, decoder_stages, decoder_mask_count = _profile_stages(
                torch,
                runtime,
                profile_inputs,
                result.response,
                result.boxes,
                recorder,
                torch_trace,
            )

        summary = {
            "model": "wevisone-vl-2b",
            "task": TASK,
            "query": QUERY,
            "image_size": {"width": image.width, "height": image.height},
            "warmup_runs": WARMUP_RUNS,
            "boxes": result.boxes,
            "mask_count": len(result.masks),
            "cuda_peak_allocated_bytes": cuda_peak_allocated_bytes,
            "timings_s": {
                "runtime_startup": startup_s,
                "first_full_request_warmup": warmup_s,
                "first_request_stages": warmup_stages,
                "profiled_full_request_wall": profiled_wall_s,
                "runtime_reported_latency": result.latency_s,
                "profiled_request_stages": profiled_stages,
                "decoder_only_profile_wall": decoder_profile_s,
                "decoder_only_stages": decoder_stages,
            },
            "decoder_only_mask_count": decoder_mask_count,
            "traces": {
                "tensorrt_llm": [str(path) for path in trtllm_traces],
                "transformers_and_torch_tensorrt": str(torch_trace) if torch_trace else None,
            },
            "stage_timing_note": (
                "Stage times are inclusive. mask_decode_total includes its nested feature and decoder stages; "
                "do not sum nested entries. The first request includes lazy Transformers feature-model loading."
            ),
        }
        summary_path = PROFILE_ROOT / f"summary-{stamp}.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        print(f"Task: {TASK}")
        print(f"Boxes: {len(result.boxes)}; masks: {len(result.masks)}")
        print(f"Runtime startup: {startup_s:.2f}s")
        print(f"First full request (warm-up): {warmup_s:.2f}s")
        print(f"Profiled full request: {profiled_wall_s:.2f}s (runtime: {result.latency_s:.2f}s)")
        for name, values in profiled_stages.items():
            print(f"  {name}: {values['total_s']:.2f}s ({values['calls']} call(s))")
        if decoder_profile_s is not None:
            print(f"Decoder-only profile run: {decoder_profile_s:.2f}s")
        for trace in trtllm_traces:
            print(f"TensorRT-LLM trace: {trace}")
        if torch_trace is not None:
            print(f"Transformers/Torch-TensorRT trace: {torch_trace}")
        print(f"Timing summary: {summary_path}")
    finally:
        for restore in reversed(restorers):
            restore()
        runtime.close()
        for backend in reversed(started_backends):
            backend.close()
        processor.close()


if __name__ == "__main__":
    main()
