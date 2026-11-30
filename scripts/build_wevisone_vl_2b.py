#!/usr/bin/env python3
"""Compile the released WeVisOne pixel decoder as a strict Torch-TensorRT AOT program."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from microformer.models.wevisone_vl_2b.configuration_wevisone_vl import WeVisOneConfig
from microformer.models.wevisone_vl_2b.decoder import build_mask_decoder_from_qwen
from microformer.models.wevisone_vl_2b.modular_wevisone_vl import WeVisOneMaskDecoderExportModule


DEFAULT_MODEL = ROOT / "checkpoints" / "wevisone-vl-2b"
DEFAULT_OUTPUT = ROOT / "artifacts" / "wevisone_vl_2b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--max-objects", type=int, default=4)
    parser.add_argument("--workspace-gib", type=float, default=1.0)
    parser.add_argument("--cpu-memory-budget-gib", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dry-run-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.image_size < 32 or args.image_size % 32:
        raise ValueError("--image-size must be a positive multiple of 32.")
    if args.max_objects < 2 or args.threads < 1:
        raise ValueError("--max-objects must be at least 2 and --threads must be positive.")
    model_path = args.model.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    config_path = model_path / "config.json"
    sidecar_path = model_path / "mask_decoder.pt"
    if not config_path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(f"Expected config.json and mask_decoder.pt under {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("Torch-TensorRT AOT export requires a CUDA device.")

    try:
        import tensorrt
        import torch_tensorrt
    except ImportError as exc:
        raise RuntimeError("Install the wevisone-vl optional dependencies in this environment.") from exc

    if torch.__version__.split("+")[0] != "2.14.0":
        raise RuntimeError(f"Builder expects PyTorch 2.14.0; found {torch.__version__}.")
    if torch_tensorrt.__version__.split("+")[0] != "2.14.0":
        raise RuntimeError(f"Builder expects Torch-TensorRT 2.14.0; found {torch_tensorrt.__version__}.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(min(args.threads, 2))

    model_config = json.loads(config_path.read_text(encoding="utf-8"))
    sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=True)
    if not isinstance(sidecar, dict) or not isinstance(sidecar.get("state_dict"), dict):
        raise ValueError(f"Invalid official decoder checkpoint: {sidecar_path}")
    cfg = WeVisOneConfig.from_dict(sidecar.get("cfg"))
    patch_size = int(model_config["vision_config"]["patch_size"])
    merge_size = int(model_config["vision_config"]["spatial_merge_size"])
    grid_size = args.image_size // patch_size
    if grid_size % merge_size:
        raise ValueError("Input image size must produce a pre-merge grid divisible by spatial_merge_size.")
    if grid_size != 28:
        raise ValueError("The configured WeVisOne runtime currently expects a 28x28 token grid.")
    device = torch.device("cuda:0")
    torch.manual_seed(2026)

    qwen_config = SimpleNamespace(
        text_config=SimpleNamespace(hidden_size=int(model_config["text_config"]["hidden_size"])),
        vision_config=SimpleNamespace(hidden_size=int(model_config["vision_config"]["hidden_size"])),
    )
    decoder = build_mask_decoder_from_qwen(SimpleNamespace(config=qwen_config), cfg)
    incompatible = decoder.load_state_dict(sidecar["state_dict"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Decoder weights do not match the released architecture: {incompatible}")
    decoder.to(device=device, dtype=torch.float32).eval()
    if hasattr(decoder, "num_parameters"):
        print(f"Pixel decoder parameters: {decoder.num_parameters():,}", flush=True)

    wrapper = WeVisOneMaskDecoderExportModule(decoder, grid_hw=(grid_size, grid_size)).eval()
    sample_inputs = (
        torch.rand(
            (1, 3, cfg.cnn_image_size, cfg.cnn_image_size),
            device=device,
            dtype=torch.float32,
        ),
        *[
            torch.randn(
                (1, int(model_config["vision_config"]["hidden_size"]), grid_size, grid_size),
                device=device,
                dtype=torch.float32,
            ) * 0.1
            for _ in range(len(cfg.vision_feature_layers))
        ],
        torch.randn((2, int(model_config["text_config"]["hidden_size"])), device=device) * 0.1,
        torch.tensor([[0.1, 0.1, 0.5, 0.6], [0.45, 0.1, 0.9, 0.7]], device=device),
    )
    dynamic_inputs = [
        *sample_inputs[:5],
        torch_tensorrt.Input(
            min_shape=(2, int(model_config["text_config"]["hidden_size"])),
            opt_shape=(2, int(model_config["text_config"]["hidden_size"])),
            max_shape=(args.max_objects, int(model_config["text_config"]["hidden_size"])),
            dtype=torch.float32,
        ),
        torch_tensorrt.Input(
            min_shape=(2, 4),
            opt_shape=(2, 4),
            max_shape=(args.max_objects, 4),
            dtype=torch.float32,
        ),
    ]
    workspace_size = int(args.workspace_gib * (1 << 30))
    cpu_memory_budget = int(args.cpu_memory_budget_gib * (1 << 30))
    print(
        f"Building fixed {grid_size}x{grid_size} vision grid with 2..{args.max_objects} engine queries.",
        flush=True,
    )
    print("Torch-TensorRT dry-run partition report:", flush=True)
    torch_tensorrt.compile(
        wrapper,
        ir="dynamo",
        inputs=dynamic_inputs,
        enabled_precisions={torch.float32},
        workspace_size=workspace_size,
        cpu_memory_budget=cpu_memory_budget,
        min_block_size=1,
        decompose_attention=True,
        optimization_level=0,
        max_aux_streams=0,
        enable_resource_partitioning=True,
        dynamically_allocate_resources=True,
        dryrun=True,
    )
    if args.dry_run_only:
        print("Dry-run complete; no AOT artifact was written.", flush=True)
        return 0
    gc.collect()
    torch.cuda.empty_cache()

    build_started = time.monotonic()
    heartbeat_stop = threading.Event()

    def report_progress() -> None:
        while not heartbeat_stop.wait(30):
            elapsed = int(time.monotonic() - build_started)
            print(f"Torch-TensorRT compilation is still running ({elapsed}s elapsed)...", flush=True)

    heartbeat = threading.Thread(target=report_progress, daemon=True)
    heartbeat.start()
    try:
        compiled = torch_tensorrt.compile(
            wrapper,
            ir="dynamo",
            inputs=dynamic_inputs,
            enabled_precisions={torch.float32},
            workspace_size=workspace_size,
            cpu_memory_budget=cpu_memory_budget,
            min_block_size=1,
            decompose_attention=True,
            optimization_level=0,
            max_aux_streams=0,
            enable_resource_partitioning=True,
            dynamically_allocate_resources=True,
            require_full_compilation=True,
        )
    finally:
        heartbeat_stop.set()
        heartbeat.join(timeout=2)

    with torch.inference_mode():
        expected = wrapper(*sample_inputs)
        actual = compiled(*sample_inputs)
    if expected.shape != actual.shape:
        raise RuntimeError(f"AOT output shape mismatch: {tuple(expected.shape)} != {tuple(actual.shape)}")
    actual_probabilities = actual.sigmoid()
    expected_probabilities = expected.sigmoid()
    max_probability_error = float((actual_probabilities - expected_probabilities).abs().max().item())
    print(f"Maximum mask-probability error: {max_probability_error:.6f}", flush=True)
    torch.testing.assert_close(
        actual_probabilities,
        expected_probabilities,
        rtol=1e-2,
        atol=1e-2,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "wevisone_mask_decoder.pt2"
    object_count = torch.export.Dim(
        "num_objects",
        min=2,
        max=args.max_objects,
    )
    torch_tensorrt.save(
        compiled,
        str(artifact_path),
        arg_inputs=list(sample_inputs),
        dynamic_shapes=(
            {},
            {},
            {},
            {},
            {},
            {0: object_count},
            {0: object_count},
        ),
    )
    artifact_manifest = {
        "format": "torch.export",
        "full_compilation_required": True,
        "model_repo_id": "tencent/WeVisOne-VL-2B",
        "model_revision": model_config.get("_commit_hash", "fcf8c8ca7fa481b514005ef591c8b72bed39618a"),
        "programs": {"mask_decoder": artifact_path.name},
        "decoder": {
            "image_size": cfg.cnn_image_size,
            "feature_grid": grid_size,
            "feature_channels": int(model_config["vision_config"]["hidden_size"]),
            "query_channels": int(model_config["text_config"]["hidden_size"]),
            "min_engine_objects": 2,
            "max_objects": args.max_objects,
            "dtype": "float32",
        },
        "torch_version": torch.__version__,
        "torch_tensorrt_version": torch_tensorrt.__version__,
        "tensorrt_version": tensorrt.__version__,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved strict AOT program: {artifact_path}", flush=True)
    print(f"AOT output shape: {tuple(actual.shape)}", flush=True)
    del compiled, wrapper, decoder, sidecar
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
