#!/usr/bin/env python3
"""Build strict SAM3 detector and tracker Torch-TensorRT AOT programs offline."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from PIL import Image

from microformer.models.sam3.modular_sam3 import (
    Sam3DetectionExportModule,
    Sam3TrackerStepExportModule,
    prepare_sam3_for_aot,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "sam3"
DEFAULT_OUTPUT = ROOT / "artifacts" / "sam3"
IMAGE_SIZE = 1008


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_CHECKPOINT, help="Local SAM3 checkpoint directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="AOT output directory")
    parser.add_argument("--sample-image", type=Path, default=ROOT / "test.jpg")
    parser.add_argument("--workspace-gib", type=float, default=1.0)
    parser.add_argument(
        "--cpu-memory-budget-gib",
        type=float,
        default=6.0,
        help="Host RAM budget for sequential TensorRT resource partitions during engine build.",
    )
    parser.add_argument("--threads", type=int, default=4, help="Limit CPU threads to keep build memory bounded.")
    parser.add_argument("--optimization-level", type=int, choices=range(0, 6), default=0)
    parser.add_argument(
        "--program",
        choices=("detector", "tracker", "all"),
        default="all",
        help="Build the open-vocabulary detector, the upstream prompt tracker, or both.",
    )
    parser.add_argument(
        "--dry-run-only",
        action="store_true",
        help="Print the supported/unsupported graph partition and stop before TensorRT compilation.",
    )
    return parser.parse_args()


def build_tracker_program(
    *,
    torch_tensorrt,
    model_path: Path,
    output_dir: Path,
    video_config,
    processor,
    sample_image: Image.Image,
    device: torch.device,
    workspace_size: int,
    optimization_level: int,
    dry_run_only: bool,
) -> bool:
    """Build SAM3's upstream prompt, memory-attention, and memory-encoder graph."""
    from transformers import Sam3TrackerVideoModel, Sam3VideoProcessor
    from transformers.models.sam3_tracker_video.processing_sam3_tracker_video import Sam3TrackerVideoProcessor

    print("Loading the checkpoint's upstream SAM3 tracker weights on CPU:", model_path, flush=True)
    tracker, loading_info = Sam3TrackerVideoModel.from_pretrained(
        str(model_path),
        config=video_config.tracker_config,
        local_files_only=True,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    if loading_info["missing_keys"] or loading_info["unexpected_keys"]:
        raise RuntimeError(
            "SAM3 tracker checkpoint weights do not match the upstream tracker model: "
            f"missing={loading_info['missing_keys'][:8]}, unexpected={loading_info['unexpected_keys'][:8]}"
        )
    tracker.to(device=device, dtype=torch.float16).eval()
    video_processor = Sam3VideoProcessor.from_pretrained(str(model_path), local_files_only=True)
    tracker_processor = Sam3TrackerVideoProcessor(
        image_processor=video_processor.image_processor,
        video_processor=video_processor.video_processor,
    )
    width, height = sample_image.size
    encoded = tracker_processor(
        images=sample_image,
        input_points=[[[[width / 2, height / 2]]]],
        input_labels=[[[1]]],
        input_boxes=[[[width * 0.25, height * 0.25, width * 0.75, height * 0.75]]],
        return_tensors="pt",
    )
    tracker_inputs = (
        encoded["pixel_values"].to(device=device, dtype=torch.float16),
        encoded["input_boxes"].to(device=device, dtype=torch.float32).reshape(1, 1, 2, 2),
        torch.tensor([[[2, 3]]], device=device, dtype=torch.int32),
    )
    feature_height, feature_width = tracker.backbone_feature_sizes[-1]
    memory_channels = tracker.mem_dim
    empty_memory = torch.zeros(
        (feature_height * feature_width, 1, memory_channels),
        device=device,
        dtype=torch.float16,
    )
    empty_pointer = torch.zeros((1, 1, tracker.hidden_dim), device=device, dtype=torch.float16)
    tracker_inputs = tracker_inputs + (
        empty_memory,
        empty_memory.clone(),
        empty_pointer,
        torch.tensor(False, device=device),
    )
    model = Sam3TrackerStepExportModule(tracker).eval()

    print("SAM3 tracker Torch-TensorRT dry-run partition report:", flush=True)
    torch_tensorrt.compile(
        model,
        ir="dynamo",
        inputs=list(tracker_inputs),
        enabled_precisions={torch.float16},
        workspace_size=workspace_size,
        min_block_size=1,
        decompose_attention=True,
        optimization_level=optimization_level,
        max_aux_streams=0,
        enable_resource_partitioning=True,
        dynamically_allocate_resources=True,
        dryrun=True,
    )
    if dry_run_only:
        print("Tracker dry-run finished; no tracker AOT artifact was written.", flush=True)
        return False

    print("Strict full TensorRT compilation of the SAM3 tracker (no PyTorch fallback):", flush=True)
    build_started = time.monotonic()
    heartbeat_stop = threading.Event()

    def report_build_progress() -> None:
        while not heartbeat_stop.wait(30):
            elapsed = int(time.monotonic() - build_started)
            print(f"SAM3 tracker TensorRT engine build is still running ({elapsed}s elapsed)...", flush=True)

    heartbeat = threading.Thread(target=report_build_progress, daemon=True)
    heartbeat.start()
    try:
        compiled = torch_tensorrt.compile(
            model,
            ir="dynamo",
            inputs=list(tracker_inputs),
            enabled_precisions={torch.float16},
            workspace_size=workspace_size,
            decompose_attention=True,
            optimization_level=optimization_level,
            max_aux_streams=0,
            enable_resource_partitioning=True,
            dynamically_allocate_resources=True,
            require_full_compilation=True,
        )
    finally:
        heartbeat_stop.set()
        heartbeat.join(timeout=2)
    with torch.inference_mode():
        reference = model(*tracker_inputs)
        actual = compiled(*tracker_inputs)
    if len(reference) != len(actual) or any(a.shape != b.shape for a, b in zip(reference, actual)):
        raise RuntimeError("Compiled SAM3 tracker output tensor shapes did not match the PyTorch reference.")

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "sam3_tracker_step.pt2"
    torch_tensorrt.save(compiled, str(artifact_path), arg_inputs=list(tracker_inputs))
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.setdefault("format", "torch.export")
    programs = manifest.setdefault("programs", {})
    programs.pop("sam3_tracker_prompt", None)
    programs["sam3_tracker_step"] = artifact_path.name
    manifest["tracker_weights_loaded"] = {
        "missing": len(loading_info["missing_keys"]),
        "unexpected": len(loading_info["unexpected_keys"]),
    }
    manifest["full_compilation_required"] = True
    manifest["tracker_state"] = {
        "memory_tokens": feature_height * feature_width,
        "memory_channels": memory_channels,
        "pointer_channels": tracker.hidden_dim,
        "temporal_slots": 1,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved strict SAM3 tracker AOT program: {artifact_path}", flush=True)
    print("Tracker output tensor shapes:", [tuple(item.shape) for item in actual], flush=True)
    return True


def main() -> int:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be at least 1.")
    if args.cpu_memory_budget_gib <= 0:
        raise ValueError("--cpu-memory-budget-gib must be greater than zero.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(args.threads, 2))
    model_path = args.model.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Expected local SAM3 config.json: {model_path}")
    if not (model_path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Expected local SAM3 model.safetensors: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("Torch-TensorRT AOT export requires a CUDA device.")
    if not args.sample_image.is_file():
        raise FileNotFoundError(f"A representative image is required for export: {args.sample_image}")

    try:
        import tensorrt
        import torch_tensorrt
        from transformers import Sam3Config, Sam3Model, Sam3VideoConfig, Sam3Processor
    except ImportError as exc:
        raise RuntimeError(
            "Install the SAM3 Torch-TensorRT extra in the existing PyTorch environment before building."
        ) from exc

    if torch.__version__.split("+")[0] != "2.14.0":
        raise RuntimeError(f"Builder was matched to PyTorch 2.14.0; found {torch.__version__}.")
    if torch_tensorrt.__version__.split("+")[0] != "2.14.0":
        raise RuntimeError(f"Builder was matched to Torch-TensorRT 2.14.0; found {torch_tensorrt.__version__}.")

    device = torch.device("cuda:0")
    processor = Sam3Processor.from_pretrained(str(model_path), local_files_only=True)
    image = Image.open(args.sample_image).convert("RGB")
    video_config = Sam3VideoConfig.from_pretrained(str(model_path), local_files_only=True)
    if args.program == "tracker":
        build_tracker_program(
            torch_tensorrt=torch_tensorrt,
            model_path=model_path,
            output_dir=output_dir,
            video_config=video_config,
            processor=processor,
            sample_image=image,
            device=device,
            workspace_size=int(args.workspace_gib * (1 << 30)),
            optimization_level=args.optimization_level,
            dry_run_only=args.dry_run_only,
        )
        return 0

    print(f"Loading local checkpoint on CPU: {model_path}", flush=True)
    detector_config = video_config.detector_config
    if isinstance(detector_config, dict):
        detector_config = Sam3Config(**detector_config)
    detector, loading_info = Sam3Model.from_pretrained(
        str(model_path),
        config=detector_config,
        local_files_only=True,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        output_loading_info=True,
    )
    if loading_info["missing_keys"]:
        raise RuntimeError(
            "SAM3 detector checkpoint is missing model weights: "
            f"{loading_info['missing_keys'][:8]}"
        )
    detector = detector.eval()
    gc.collect()
    detector.to(device=device, dtype=torch.float16).eval()
    detector = prepare_sam3_for_aot(detector, image_size=IMAGE_SIZE)

    encoded = processor(images=image, text="object", return_tensors="pt")
    pixel_values = encoded["pixel_values"].to(device=device, dtype=torch.float16)
    input_ids = encoded["input_ids"].to(device=device, dtype=torch.int32)
    attention_mask = encoded["attention_mask"].to(device=device, dtype=torch.bool)
    # Keep box inputs present in every execution. A -10 label marks this box as padding,
    # allowing the same compiled program to serve text-only and geometry-prompt requests.
    input_boxes = torch.zeros((pixel_values.shape[0], 1, 4), device=device, dtype=torch.float16)
    input_boxes_labels = torch.full((pixel_values.shape[0], 1), -10, device=device, dtype=torch.int32)
    sample_inputs = (pixel_values, input_ids, attention_mask, input_boxes, input_boxes_labels)
    model = Sam3DetectionExportModule(detector).eval()

    print("Torch-TensorRT dry-run partition report:", flush=True)
    try:
        torch_tensorrt.compile(
            model,
            ir="dynamo",
            inputs=list(sample_inputs),
            enabled_precisions={torch.float16},
            workspace_size=int(args.workspace_gib * (1 << 30)),
            cpu_memory_budget=int(args.cpu_memory_budget_gib * (1 << 30)),
            min_block_size=1,
            decompose_attention=True,
            optimization_level=args.optimization_level,
            max_aux_streams=0,
            enable_resource_partitioning=True,
            dynamically_allocate_resources=True,
            dryrun=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Torch-TensorRT dry-run failed; no AOT artifact was written: {exc}") from exc
    if args.dry_run_only:
        print("Dry-run finished; no AOT artifact was written.", flush=True)
        return 0

    print("Strict full TensorRT compilation (no PyTorch fallback):", flush=True)
    build_started = time.monotonic()
    heartbeat_stop = threading.Event()

    def report_build_progress() -> None:
        while not heartbeat_stop.wait(30):
            elapsed = int(time.monotonic() - build_started)
            print(f"TensorRT engine build is still running ({elapsed}s elapsed)...", flush=True)

    heartbeat = threading.Thread(target=report_build_progress, daemon=True)
    heartbeat.start()
    try:
        compiled = torch_tensorrt.compile(
            model,
            ir="dynamo",
            inputs=list(sample_inputs),
            enabled_precisions={torch.float16},
            workspace_size=int(args.workspace_gib * (1 << 30)),
            cpu_memory_budget=int(args.cpu_memory_budget_gib * (1 << 30)),
            decompose_attention=True,
            optimization_level=args.optimization_level,
            max_aux_streams=0,
            enable_resource_partitioning=True,
            dynamically_allocate_resources=True,
            require_full_compilation=True,
        )
    finally:
        heartbeat_stop.set()
        heartbeat.join(timeout=2)
    with torch.inference_mode():
        reference = model(*sample_inputs)
        actual = compiled(*sample_inputs)
    if len(reference) != len(actual) or any(a.shape != b.shape for a, b in zip(reference, actual)):
        raise RuntimeError("Compiled SAM3 output tensor shapes did not match the PyTorch reference.")

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "sam3_detector.pt2"
    torch_tensorrt.save(compiled, str(artifact_path), arg_inputs=list(sample_inputs))
    metadata = {
        "format": "torch.export",
        "torch": torch.__version__,
        "torch_tensorrt": torch_tensorrt.__version__,
        "tensorrt": tensorrt.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "dtype": "float16",
        "image_size": IMAGE_SIZE,
        "full_compilation_required": True,
        "model_path": str(model_path),
    }
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update(metadata)
    programs = manifest.setdefault("programs", {})
    programs["sam3_detector"] = artifact_path.name
    programs.pop("sam3_tracker_prompt", None)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved strict TensorRT AOT program: {artifact_path}", flush=True)
    print("Output tensor shapes:", [tuple(item.shape) for item in actual], flush=True)
    if args.program == "detector":
        return 0

    del detector, model, compiled, actual, reference
    gc.collect()
    torch.cuda.empty_cache()
    build_tracker_program(
        torch_tensorrt=torch_tensorrt,
        model_path=model_path,
        output_dir=output_dir,
        video_config=video_config,
        processor=processor,
        sample_image=image,
        device=device,
        workspace_size=int(args.workspace_gib * (1 << 30)),
        optimization_level=args.optimization_level,
        dry_run_only=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
